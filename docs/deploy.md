# Deploying the public demo

The demo runs on Google Cloud Run in Mumbai (`asia-south1`), with 0 to 1 instances. Sarvam does the speech and Gemini words the answers. The image has no local speech models, so it is smaller and wakes sooner than the full one.

## Once, by the account owner

Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), then:

```bash
gcloud auth login
gcloud projects create YOUR_PROJECT_ID          # any unused name, for example grounded-voice-1234
gcloud config set project YOUR_PROJECT_ID

gcloud billing accounts list                    # copy the ACCOUNT_ID
gcloud billing projects link YOUR_PROJECT_ID --billing-account=ACCOUNT_ID

gcloud services enable billingbudgets.googleapis.com
gcloud billing budgets create --billing-account=ACCOUNT_ID --display-name="Grounded Voice" \
  --budget-amount=100INR --filter-projects=projects/YOUR_PROJECT_ID \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
```

`100INR` works only if the billing account is in rupees. **A budget sends an email. It does not stop spending.**

## Each deployment

```bash
bash scripts/deploy.sh          # build and deploy
bash scripts/deploy.sh keys     # the same, after changing a key in .env
```

The script reads the two keys from `.env` and stores them in Secret Manager. They are not in the image or in any command line.

## What limits the cost

| Limit | Value | Set by |
|---|---|---|
| Questions per visitor per day | 30 | `QUESTIONS_PER_VISITOR` |
| Questions per day, everyone together | 150 | `QUESTIONS_PER_DAY` |
| Instances | 0 to 1 | `--max-instances` |
| A connection with no questions | closed after 5 minutes | `IDLE_CLOSE_S` |

- Days change at midnight in India. The counts are a small file in a Cloud Storage bucket, so they survive the server going to sleep. Visitors are stored as daily hashes, not addresses.
- People behind one address, such as an office or a mobile network, share one visitor limit.
- An open page keeps the instance running, and Cloud Run bills it as active. The page disconnects after three quiet minutes. The free tier covers about 50 hours a month at one CPU.
- Someone determined could keep reconnecting. One instance running all day costs roughly 2 to 3 US dollars.

## Taking it down

```bash
gcloud run services delete grounded-voice --region=asia-south1
```
