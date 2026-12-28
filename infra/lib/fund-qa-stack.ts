import * as path from "path";
import { CfnOutput, Duration, RemovalPolicy, Stack, StackProps } from "aws-cdk-lib";
import * as apigw from "aws-cdk-lib/aws-apigateway";
import * as dynamodb from "aws-cdk-lib/aws-dynamodb";
import * as iam from "aws-cdk-lib/aws-iam";
import * as lambda from "aws-cdk-lib/aws-lambda";
import { Construct } from "constructs";

// One POST /ask endpoint: API Gateway -> Python Lambda -> Claude on Bedrock, with each question logged to DynamoDB.
export class FundQaStack extends Stack {
  constructor(scope: Construct, id: string, props?: StackProps) {
    super(scope, id, props);

    const log = new dynamodb.Table(this, "QuestionLog", {
      partitionKey: { name: "id", type: dynamodb.AttributeType.STRING },
      billingMode: dynamodb.BillingMode.PAY_PER_REQUEST,
      removalPolicy: RemovalPolicy.DESTROY, // demo project: delete the table with the stack
    });

    const repoRoot = path.join(__dirname, "..", "..", ".."); // dist/lib -> repo root
    const fn = new lambda.Function(this, "AskFunction", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "api.handler.handler",
      // built by scripts/build_lambda.sh: handler, src/, docs/ and the anthropic library
      code: lambda.Code.fromAsset(path.join(repoRoot, "build", "lambda")),
      timeout: Duration.seconds(30),
      memorySize: 512,
      environment: {
        TABLE_NAME: log.tableName,
        CHAT_MODEL_ID: this.node.tryGetContext("chatModelId") ?? "us.anthropic.claude-opus-5-6",
      },
    });
    log.grantWriteData(fn);
    fn.addToRolePolicy(new iam.PolicyStatement({
      actions: ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
      resources: ["*"],
    }));

    const api = new apigw.RestApi(this, "AskApi", { restApiName: "fund-doc-qa" });
    api.root.addResource("ask").addMethod("POST", new apigw.LambdaIntegration(fn));

    new CfnOutput(this, "AskUrl", { value: `${api.url}ask` });
  }
}
