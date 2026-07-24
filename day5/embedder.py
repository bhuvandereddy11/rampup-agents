import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def get_embedding(text: str) -> list[float]:
    """Call AWS Bedrock Titan to turn a piece of text into a 1024-number vector."""
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text}),
    )
    result = json.loads(response["body"].read())
    return result["embedding"]


if __name__ == "__main__":
    test_vector = get_embedding("Segregation of children in public schools violates the Equal Protection Clause.")
    print(f"Vector length: {len(test_vector)}")
    print(f"First 5 numbers: {test_vector[:5]}")