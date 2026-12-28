# fund-doc-qa

Ask questions about mutual fund and ETF fees and get answers with citations to the source text.

The documents are two SEC investor bulletins (public domain, in `docs/`):
"Mutual Fund and ETF Fees and Expenses" and "Characteristics of Mutual Funds and ETFs".

## How it works

1. `chunk.py` splits each document by section into chunks of about 120 words, with a 20-word overlap.
2. `retrieve.py` finds the top 3 chunks for a question. BM25 is the default and needs no setup.
   There is also an embeddings option that uses Amazon Titan on Bedrock.
3. `answer.py` numbers the chunks, sends them to Claude on Bedrock, and asks for an answer that
   cites the chunk numbers. If the chunks don't have the answer, the model says so.
4. `evaluate.py` runs the 30 test questions in `eval/questions.jsonl`. 27 have a known answer and
   the sentence that supports it; 3 are not covered by the documents and should get "can't find".
   - Retrieval check (offline): does the supporting sentence appear in the top 1 or top 3 chunks?
   - Answer check (Bedrock): Claude answers each question, then a second Claude call grades the
     answer against the reference as correct or not, and grounded in its citations or not.
5. `api/handler.py` is an AWS Lambda behind API Gateway: `POST /ask` with `{"question": "..."}`.
   Each question and answer is logged to DynamoDB.
6. `infra/` is the AWS CDK stack in TypeScript (API Gateway, Lambda, DynamoDB, IAM for Bedrock).

## Results

Retrieval with BM25, 27 answerable questions:

| chunk size (words) | chunks | hit@1 | hit@3 | MRR  |
|-------------------:|-------:|------:|------:|-----:|
| 40                 | 124    | 0.78  | 0.81  | 0.79 |
| 80                 | 66     | 0.74  | 0.96  | 0.84 |
| 120                | 46     | 0.81  | 1.00  | 0.90 |
| 200                | 31     | 0.85  | 1.00  | 0.92 |

Small chunks split the supporting sentence from the words in the question, so recall drops.
120 words keeps hit@3 at 1.00 while keeping the prompt short.

Answer accuracy and groundedness from the judge: run `python -m fundqa.evaluate --judge` (see below).

## Run it

```
pip install -r requirements.txt
python -m pytest                      # 9 tests, no AWS needed (the model is faked)
PYTHONPATH=src python -m fundqa.evaluate                 # retrieval only, offline
```

With AWS credentials and Bedrock model access in your region:

```
PYTHONPATH=src python -m fundqa.evaluate --judge         # answers + judge scores
PYTHONPATH=src python -m fundqa.evaluate --embeddings    # Titan embeddings instead of BM25
```

Results are written to `results/`. The model IDs can be changed with `CHAT_MODEL_ID` and
`EMBED_MODEL_ID`.

## Deploy

Needs Node.js, the AWS CLI configured, and `cdk bootstrap` run once for the account and region.

```
cd infra
npm install
npm run deploy
```

The output `AskUrl` is the endpoint:

```
curl -X POST "$ASK_URL" -d '{"question": "Who is a redemption fee paid to?"}'
```

`cdk destroy` removes everything, including the log table.
