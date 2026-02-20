import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.processing import ScriptProcessor, ProcessingOutput, ProcessingInput

JOB_ID = "XYZ"
BUCKET_NAME = "s3-bucket-name"
ROLE = sagemaker.get_execution_role()

job_id_param = ParameterString(name="JobID", default_value=JOB_ID)
bucket_param = ParameterString(name="BucketName", default_value=BUCKET_NAME)

dataset_pattern_param = ParameterString(name="DatasetPattern", default_value="pattern")
input_prefix_param = ParameterString(name="InputPrefix", default_value="datasets")
output_prefix_param = ParameterString(name="OutputPrefix", default_value="autopilot-output")

max_candidates_param = ParameterString(name="MaxCandidates", default_value="5")
max_runtime_param = ParameterString(name="MaxRuntimePerJob", default_value="7200")
min_accuracy_param = ParameterString(name="MinAccuracy", default_value="0.75")
mode_param = ParameterString(name="Mode", default_value="HYPERPARAMETER_TUNING")

target_cols_param = ParameterString(
    name="TargetColumns",
    default_value='["Target-1","Target-2"]',
)
input_features_param = ParameterString(
    name="InputFeatures",
    default_value='["Input-1","Input-2"',
)

prep_script = r"""
import json
import pandas as pd
import boto3
import sys

bucket = sys.argv[1]
input_prefix = sys.argv[2]
pattern = sys.argv[3]
output_prefix = sys.argv[4]
target_cols = json.loads(sys.argv[5])
input_features = json.loads(sys.argv[6])

s3_client = boto3.client("s3")

# Find latest dataset
response = s3_client.list_objects_v2(Bucket=bucket, Prefix=input_prefix)
matching_files = [
    obj for obj in response.get("Contents", [])
    if pattern in obj["Key"] and obj["Key"].endswith(".csv")
]

if not matching_files:
    raise ValueError(f"No files matching pattern '{pattern}' found")

sorted_files = sorted(matching_files, key=lambda x: x["LastModified"], reverse=True)
latest = sorted_files[0]
dataset_file = latest["Key"].split("/")[-1]

# Validate dataset size (basic guardrail)
if len(sorted_files) > 1:
    previous = sorted_files[1]
    if latest["Size"] < previous["Size"] * 0.9:
        raise ValueError(
            f"Dataset size validation failed: current={latest['Size']}, previous={previous['Size']}"
        )

# Download and process
s3_client.download_file(bucket, f"{input_prefix}/{dataset_file}", "data.csv")
df = pd.read_csv("data.csv", quoting=1, dtype=str)

prepared = {}
for target_col in target_cols:
    df_target = df[input_features + [target_col]].dropna(subset=[target_col])
    local_file = f"train_{target_col}.csv"
    df_target.to_csv(local_file, index=False, quoting=1)
    s3_key = f"{output_prefix}/prepared/{local_file}"
    s3_client.upload_file(local_file, bucket, s3_key)
    prepared[target_col] = {
        "s3_uri": f"s3://{bucket}/{s3_key}",
        "row_count": len(df_target),
    }

with open("/opt/ml/processing/output/prepared.json", "w") as f:
    json.dump(prepared, f)
"""

launch_script = r"""
import json
import boto3
import time
import sys
import os
from datetime import datetime

region = os.environ.get("AWS_REGION", "us-east-1")
sm_client = boto3.client("sagemaker", region_name=region)

with open("/opt/ml/processing/input/prepared.json") as f:
    prepared_data = json.load(f)

job_id = sys.argv[1]
bucket = sys.argv[2]
output_prefix = sys.argv[3]
max_candidates = int(sys.argv[4])
max_runtime = int(sys.argv[5])
min_accuracy = float(sys.argv[6])
mode = sys.argv[7]
role = sys.argv[8]

timestamp = datetime.now().strftime("%Y%m%d%H%M")

jobs = {}

# Launch one AutoML job per target
for idx, (target_col, data_info) in enumerate(prepared_data.items()):
    target_short = target_col[:8].lower().replace("_", "")
    job_name = f"{job_id}-aml-{target_short}-{timestamp}-{idx}"

    sm_client.create_auto_ml_job(
        AutoMLJobName=job_name,
        InputDataConfig=[
            {
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": data_info["s3_uri"],
                    }
                },
                "TargetAttributeName": target_col,
            }
        ],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/{output_prefix}/jobs/{job_name}"},
        AutoMLJobConfig={
            "CompletionCriteria": {
                "MaxCandidates": max_candidates,
                "MaxRuntimePerTrainingJobInSeconds": max_runtime,
            },
            "Mode": mode,
        },
        AutoMLJobObjective={"MetricName": "Accuracy"},
        ProblemType="MulticlassClassification",
        RoleArn=role,
    )
    jobs[target_col] = job_name

# Wait for all jobs to complete
while True:
    all_done = True
    for job_name in jobs.values():
        resp = sm_client.describe_auto_ml_job(AutoMLJobName=job_name)
        if resp["AutoMLJobStatus"] not in ["Completed", "Failed", "Stopped"]:
            all_done = False
    if all_done:
        break
    time.sleep(300)

ts = datetime.now().strftime("%Y%m%d%H%M%S")
s3_client = boto3.client("s3")

for target_col, job_name in jobs.items():
    resp = sm_client.describe_auto_ml_job(AutoMLJobName=job_name)
    if resp["AutoMLJobStatus"] == "Completed" and "BestCandidate" in resp:
        best = resp["BestCandidate"]
        accuracy = best["FinalAutoMLJobObjectiveMetric"]["Value"]

        if accuracy >= min_accuracy:
            endpoint_name = f"{job_id}-autopilot-{target_col.lower()}-endpoint"
            model_name = f"{job_id}-model-{target_col.lower()}-{ts}"
            config_name = f"{job_id}-config-{target_col.lower()}-{ts}"

            containers = best["InferenceContainers"]

            # Ensure probabilities are returned (Autopilot-style env vars)
            if len(containers) == 3:
                containers[1]["Environment"] = containers[1].get("Environment", {})
                containers[1]["Environment"]["SAGEMAKER_INFERENCE_OUTPUT"] = "predicted_label,probability,probabilities"
                containers[2]["Environment"] = containers[2].get("Environment", {})
                containers[2]["Environment"]["SAGEMAKER_INFERENCE_INPUT"] = "predicted_label,probability,probabilities"
                containers[2]["Environment"]["SAGEMAKER_INFERENCE_OUTPUT"] = "predicted_label,probability,probabilities,labels"
            elif len(containers) == 1:
                containers[0]["Environment"] = containers[0].get("Environment", {})
                containers[0]["Environment"]["SAGEMAKER_INFERENCE_OUTPUT"] = "predicted_label,probability,probabilities,labels"

            # Create model package group
            group_name = f"{job_id}-{target_col.replace('_','-')}-models"
            try:
                sm_client.create_model_package_group(
                    ModelPackageGroupName=group_name,
                    ModelPackageGroupDescription=f"Models for {target_col}",
                )
            except Exception:
                pass

            # Upload metrics
            metrics_dict = {"classification_metrics": {"accuracy": {"value": accuracy}}}
            metrics_file = f"metrics-{ts}.json"
            with open(metrics_file, "w") as f:
                json.dump(metrics_dict, f)

            metrics_s3_key = f"{output_prefix}/metrics/{job_name}/{metrics_file}"
            s3_client.upload_file(metrics_file, bucket, metrics_s3_key)

            # Register model
            register_response = sm_client.create_model_package(
                ModelPackageGroupName=group_name,
                ModelPackageDescription=f"AutoML accuracy: {accuracy:.4f}",
                InferenceSpecification={
                    "Containers": containers,
                    "SupportedContentTypes": ["text/csv"],
                    "SupportedResponseMIMETypes": ["text/csv"],
                    "SupportedRealtimeInferenceInstanceTypes": ["ml.t2.medium"],
                },
                ModelMetrics={
                    "ModelQuality": {
                        "Statistics": {
                            "ContentType": "application/json",
                            "S3Uri": f"s3://{bucket}/{metrics_s3_key}",
                        }
                    }
                },
                ModelApprovalStatus="PendingManualApproval",
            )
            model_package_arn = register_response["ModelPackageArn"]

            # Compare with current approved model (deploy only if better)
            should_deploy = False
            approved = sm_client.list_model_packages(
                ModelPackageGroupName=group_name,
                ModelApprovalStatus="Approved",
                SortBy="CreationTime",
                SortOrder="Descending",
                MaxResults=1,
            )

            if approved.get("ModelPackageSummaryList"):
                current_pkg_arn = approved["ModelPackageSummaryList"][0]["ModelPackageArn"]
                current_pkg = sm_client.describe_model_package(ModelPackageName=current_pkg_arn)
                current_metrics_uri = current_pkg["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]

                # Parse and download current metrics
                # (Expected: s3://bucket/key...)
                parts = current_metrics_uri.split("/")
                current_bucket = parts[2]
                current_key = "/".join(parts[3:])
                s3_client.download_file(current_bucket, current_key, "current_metrics.json")

                with open("current_metrics.json") as f:
                    current_metrics = json.load(f)

                current_accuracy = current_metrics["classification_metrics"]["accuracy"]["value"]
                if accuracy > current_accuracy:
                    should_deploy = True
            else:
                # First approved model baseline
                should_deploy = True

            if should_deploy:
                sm_client.update_model_package(
                    ModelPackageArn=model_package_arn,
                    ModelApprovalStatus="Approved",
                )

                sm_client.create_model(
                    ModelName=model_name,
                    ExecutionRoleArn=role,
                    PrimaryContainer={"ModelPackageName": model_package_arn},
                )

                sm_client.create_endpoint_config(
                    EndpointConfigName=config_name,
                    ProductionVariants=[
                        {
                            "VariantName": "AllTraffic",
                            "ModelName": model_name,
                            "InstanceType": "ml.t2.medium",
                            "InitialInstanceCount": 1,
                        }
                    ],
                )

                try:
                    sm_client.describe_endpoint(EndpointName=endpoint_name)
                    sm_client.update_endpoint(
                        EndpointName=endpoint_name,
                        EndpointConfigName=config_name,
                    )
                except Exception:
                    sm_client.create_endpoint(
                        EndpointName=endpoint_name,
                        EndpointConfigName=config_name,
                    )
"""

def create_pipeline():
    processor = ScriptProcessor(
        role=ROLE,
        image_uri=sagemaker.image_uris.retrieve(
            "sklearn",
            boto3.Session().region_name,
            version="1.0-1",
        ),
        instance_type="ml.t3.medium",
        instance_count=1,
        command=["python3"],
    )

    # Step 1: Discover + prepare data
    with open("/tmp/prep_data.py", "w") as f:
        f.write(prep_script)

    prep_step = ProcessingStep(
        name="PrepareData",
        processor=processor,
        code="/tmp/prep_data.py",
        job_arguments=[
            bucket_param,
            input_prefix_param,
            dataset_pattern_param,
            output_prefix_param,
            target_cols_param,
            input_features_param,
        ],
        outputs=[
            ProcessingOutput(
                output_name="prepared",
                source="/opt/ml/processing/output",
            )
        ],
    )

    # Step 2: Launch + deploy
    with open("/tmp/launch_deploy.py", "w") as f:
        f.write(launch_script)

    launch_step = ProcessingStep(
        name="LaunchAndDeploy",
        processor=processor,
        code="/tmp/launch_deploy.py",
        job_arguments=[
            job_id_param,
            bucket_param,
            output_prefix_param,
            max_candidates_param,
            max_runtime_param,
            min_accuracy_param,
            mode_param,
            ROLE,
        ],
        inputs=[
            ProcessingInput(
                source=prep_step.properties.ProcessingOutputConfig.Outputs["prepared"].S3Output.S3Uri,
                destination="/opt/ml/processing/input",
            )
        ],
    )

    pipeline = Pipeline(
        name=f"{JOB_ID}-autopilot-pipeline",
        parameters=[
            job_id_param,
            bucket_param,
            dataset_pattern_param,
            input_prefix_param,
            output_prefix_param,
            max_candidates_param,
            max_runtime_param,
            min_accuracy_param,
            mode_param,
            target_cols_param,
            input_features_param,
        ],
        steps=[prep_step, launch_step],
    )
    return pipeline


if __name__ == "__main__":
    pipeline = create_pipeline()
    pipeline.upsert(role_arn=ROLE)
    print(f"Pipeline created: {pipeline.name}")
    execution = pipeline.start()
    print(f"Execution started: {execution.arn}")
