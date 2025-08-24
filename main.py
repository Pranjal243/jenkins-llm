import requests
import json
import openai
import sys
from pydantic.v1 import BaseSettings, ValidationError

class Settings(BaseSettings):
    """Loads and validates settings from a .env file."""
    JENKINS_URL: str
    JENKINS_USER: str 
    JENKINS_API_TOKEN: str
    GROQ_API_KEY: str
    GROQ_API_BASE_URL: str = "https://api.groq.com/openai/v1"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

try:
    settings = Settings()
except ValidationError as e:
    print(f"Configuration error:\n{e}")
    print("\nPlease ensure you have a .env file with values for JENKINS_API_TOKEN and GROQ_API_KEY.")
    sys.exit(1)

# Configure the client to use Groq's OpenAI-compatible API
client = openai.OpenAI(
    api_key=settings.GROQ_API_KEY,
    base_url=settings.GROQ_API_BASE_URL,
)

def get_jenkins_jobs_with_params():
    """Fetches a list of jobs and their parameters from Jenkins."""
    try:
        jenkins_url = settings.JENKINS_URL.rstrip('/')
        # The tree parameter gets job names and their parameter definitions
        url = f"{jenkins_url}/api/json?tree=jobs[name,property[parameterDefinitions[name]]]"
        resp = requests.get(
            url,
            auth=(settings.JENKINS_USER, settings.JENKINS_API_TOKEN),
            timeout=30
        )
        resp.raise_for_status()
        jobs_data = resp.json()

        job_details = []
        for job in jobs_data.get('jobs', []):
            job_name = job['name']
            params = []
            # Parameters are nested inside 'property'
            for prop in job.get('property', []):
                if 'parameterDefinitions' in prop:
                    params.extend([p['name'] for p in prop.get('parameterDefinitions', []) if 'name' in p])
            job_details.append({'name': job_name, 'parameters': params})
        return job_details
    except requests.exceptions.RequestException as e:
        print(f"💥 Failed to get Jenkins jobs: {e}", file=sys.stderr)
    except json.JSONDecodeError:
        print("💥 Failed to decode JSON from Jenkins jobs response.", file=sys.stderr)
    return []

def call_llm(command: str, jobs_with_params: list[dict]):
    try:
        system_prompt = f"""You are a helpful assistant that converts natural language commands into Jenkins job JSON.
You will be given a list of available Jenkins jobs and their defined parameters. Your task is to:
1. Select the best matching job from the list based on the user's command.
2. Extract any parameter values from the user's command that match the parameters for the selected job.

Available jobs and their parameters: {json.dumps(jobs_with_params)}

Output only a valid JSON object with a 'job' key (the name of the selected job) and an optional 'parameters' key (a dictionary of parameter names and values).
- The job name in the 'job' key MUST be one of the available job names.
- The keys in the 'parameters' dictionary, if present, MUST be valid parameter names for the selected job. If a job has no parameters, do not include the 'parameters' key or set it to null.
- If the user command implies parameters for a job that takes none, do not invent parameters.
"""
        response = client.chat.completions.create(
            model="llama3-8b-8192",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": command}
            ]
        )
        parsed_response = json.loads(response.choices[0].message.content)

        job_name = parsed_response.get("job")
        available_jobs = {j['name']: j['parameters'] for j in jobs_with_params}

        if not job_name or job_name not in available_jobs:
            print(f"💥 LLM returned an invalid job name: '{job_name}'.", file=sys.stderr)
            print(f"   Please choose from: {', '.join(available_jobs.keys())}", file=sys.stderr)
            return None

        # Validate that the returned parameters are valid for the selected job.
        if "parameters" in parsed_response and parsed_response["parameters"] is not None:
            valid_params = available_jobs[job_name]
            if not valid_params and parsed_response["parameters"]:
                print(f"💥 LLM returned parameters for job '{job_name}' which takes no parameters.", file=sys.stderr)
                return None

            for param_name in parsed_response["parameters"]:
                if param_name not in valid_params:
                    print(f"💥 LLM returned an invalid parameter '{param_name}' for job '{job_name}'.", file=sys.stderr)
                    print(f"   Valid parameters are: {', '.join(valid_params) or 'None'}", file=sys.stderr)
                    return None

        return parsed_response
    except openai.APIError as e:
        print(f"💥 LLM API error: {e}", file=sys.stderr)
    except json.JSONDecodeError:
        print("💥 Failed to decode JSON from LLM response.", file=sys.stderr)
    return None

def trigger_jenkins(job, params=None):
    try:
        jenkins_url = settings.JENKINS_URL.rstrip('/')
        if params:
            url = f"{jenkins_url}/job/{job}/buildWithParameters"
            # For /buildWithParameters, parameters can be sent as form data directly
            resp = requests.post(url, auth=(settings.JENKINS_USER, settings.JENKINS_API_TOKEN), data=params, timeout=30)
        else:
            url = f"{jenkins_url}/job/{job}/build"
            resp = requests.post(url, auth=(settings.JENKINS_USER, settings.JENKINS_API_TOKEN), timeout=30)

        resp.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)
        return resp.status_code
    except requests.exceptions.RequestException as e:
        print(f"💥 Failed to trigger Jenkins job '{job}': {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    jobs_with_params = get_jenkins_jobs_with_params()
    if not jobs_with_params:
        print("Could not retrieve job list from Jenkins. Exiting.", file=sys.stderr)
        sys.exit(1)

    job_names = [j['name'] for j in jobs_with_params]
    print(f"✅ Found Jenkins jobs: {', '.join(job_names)}")
    cmd = input("🧑 Enter command: ")
    parsed = call_llm(cmd, jobs_with_params)
    if parsed and "job" in parsed:
        job_name = parsed['job']
        status = trigger_jenkins(job_name, parsed.get("parameters"))
        if status:
            print(f"✅ Jenkins job '{job_name}' triggered successfully. Status: {status}")
    else:
        print("Could not proceed with Jenkins job trigger.", file=sys.stderr)
