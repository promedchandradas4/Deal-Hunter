# Deal Hunter

An autonomous, multi-agent bargain finder. It scans deal feeds, estimates what each product is
actually worth with an ensemble of pricing models, lets a critic agent hunt for false positives,
and puts only the survivors into a **human review queue**. Nothing is sent to your phone until you
approve it.

## Contents

1. [What it does](#what-it-does)
2. [How a deal flows through the system](#how-a-deal-flows-through-the-system)
3. [Project structure](#project-structure)
4. [Run it locally](#run-it-locally)
5. [Configuration](#configuration)
6. [Docker](#docker)
7. [Deploy to AWS EC2](#deploy-to-aws-ec2)
8. [Security notes](#security-notes)
9. [Testing](#testing)
10. [Known limitations](#known-limitations)

## What it does

| Capability | Detail |
|---|---|
| Deal scanning | Reads RSS deal feeds (`feedparser` + `BeautifulSoup`) and lets an LLM pick the most detailed listings. |
| Ensemble pricing | Combines up to three pricers: a frontier LLM with RAG over similar priced products, a fine-tuned Llama specialist (Modal) and a neural network. Confidence comes from how closely they agree. |
| Graceful degradation | Works with just an API key. Optional pricers join when configured, and a failing pricer is skipped instead of breaking the run. |
| Critic agent | Challenges each promising deal: accessories, refurbished units, rebates, multi-packs, implausible estimates, vague descriptions. |
| Human review queue | Approve to send a Pushover alert, or reject and never see the deal again. |
| SQLite memory | De-duplicates deals and keeps every decision and alert. |
| Web app | A landing page at `/`, the dashboard at `/app/`, and a health check at `/healthz`. |

## How a deal flows through the system

```
scan RSS feeds
   -> price each candidate with the ensemble (confidence attached)
   -> discount = estimate - price
        below threshold  -> remembered, ignored
        above threshold  -> critic check
             not genuine, or low confidence -> FLAGGED (a human can still override)
             genuine                        -> PENDING REVIEW (or auto-alert, if enabled and very strong)
   -> human approves -> alert sent     human rejects -> remembered, never shown again
```

If the critic itself fails, the deal is flagged as unreviewed rather than passed off as verified.

## Project structure

```
app.py               Web server: landing page, health check, dashboard, security headers, gzip
dashboard.py         Gradio dashboard (review queue, price check, all deals, product map)
ui_theme.py          Dashboard theme and styles
landing/             Landing page (index.html and assets/)
dealhunter/          The agents
  scanner_agent.py     reads feeds, picks candidates
  frontier_agent.py    frontier LLM + RAG pricer
  specialist_agent.py  fine-tuned Llama pricer (Modal)
  neural_network_agent.py, deep_neural_network.py   neural-network pricer
  ensemble_agent.py    combines pricers, computes confidence
  critic_agent.py      false-positive check
  planning_agent.py    orchestrates the pipeline
  autonomous_planning_agent.py   tool-calling variant of the planner
  messaging_agent.py   Pushover alerts
  memory.py            SQLite memory and review queue
  vectorstore.py       builds the product Chroma store
  evaluate.py, evaluator.py      pricing-accuracy harness
deploy/              push-to-ecr.sh (local) and ec2-deploy.sh (on the instance)
tests/               Offline tests
Dockerfile           Multi-stage image, non-root user, health check
docker-compose.yml   Runs the container with a data volume
pyproject.toml, uv.lock   The one list of dependencies
.env                 Your settings and keys (git-ignored, never copied into the image)
```

## Run it locally

Requires Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
# edit .env and set OPENAI_API_KEY
uv run python app.py
```

Open `http://localhost:8080` for the landing page and `http://localhost:8080/app/` for the dashboard.
Set `TEST_MODE=true` in `.env` to use built-in sample deals instead of live feeds (pricing and the
critic still call your model).

Optional extras:

```bash
uv sync --extra ml                           # torch, scikit-learn, sentence-transformers, modal
uv run python -m dealhunter.vectorstore      # build the RAG product store
uv run python -m dealhunter.evaluate --size 50
```

## Configuration

Everything lives in `.env`, commented section by section. The important settings:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY`, `LLM_BASE_URL` | LLM provider. Any OpenAI-compatible endpoint works. |
| `SCANNER_MODEL`, `FRONTIER_MODEL`, `CRITIC_MODEL`, `MESSAGE_MODEL` | Model used by each agent. |
| `FEEDS`, `DEALS_PER_FEED`, `TEST_MODE` | Where deals come from. |
| `DEAL_THRESHOLD`, `MIN_CONFIDENCE` | Minimum discount ($) and agreement score. |
| `AUTO_ALERT`, `AUTO_ALERT_MIN_DISCOUNT` | Let very strong, critic-approved deals skip the queue (off by default). |
| `WATCHLIST` | Keywords the scanner should favour. |
| `USE_SPECIALIST`, `MODAL_APP`, `NN_WEIGHTS`, `WEIGHT_*` | Optional pricers and their weights. |
| `PUSHOVER_USER`, `PUSHOVER_TOKEN` | Alert delivery. Alerts are only logged if unset. |
| `APP_USERNAME`, `APP_PASSWORD` | Login for the dashboard. **Set both for anything reachable from the internet.** |

Relative paths such as `NN_WEIGHTS` are resolved from the project folder. Variables set in the real
environment take priority over `.env`.

## Docker

```bash
docker compose up --build -d      # http://localhost:8080
docker compose logs -f app
docker compose down               # add -v to also delete the saved deal memory
```

- `HTTP_PORT=8081 docker compose up -d` serves on another port.
- `INSTALL_ML=1 docker compose up --build -d` adds torch and the other ML extras. The image gets much larger.
- Deal memory lives in the `deal_data` volume, so it survives restarts and rebuilds.
- The container runs as a non-root user and answers `/healthz`, which Docker uses for its health check.

## Deploy to AWS EC2

The container serves plain HTTP on port 8080. An Application Load Balancer (ALB) with a free ACM
certificate provides HTTPS, redirects HTTP to HTTPS, and is the only thing allowed to reach the instance.

```
browser --HTTPS--> ALB (ACM certificate) --HTTP 8080--> EC2 instance --> Docker: Deal Hunter
```

**1. Push the image to ECR** (from your computer, with the AWS CLI configured):

```bash
AWS_REGION=us-east-1 ./deploy/push-to-ecr.sh
```

It prints the image address, for example `123456789012.dkr.ecr.us-east-1.amazonaws.com/deal-hunter:latest`.

**2. Create an IAM role for the instance** with the managed policies `AmazonEC2ContainerRegistryReadOnly`
and `AmazonSSMManagedInstanceCore` (the second lets you open a shell from the console without SSH).

**3. Launch the instance.**
- Amazon Linux 2023, `t3.small` or larger (use `t3.large` if you build with `INSTALL_ML=1`), 20 GB gp3 disk.
- Attach the role from step 2.
- Security group `deal-hunter-app`: allow TCP 8080 **only from the ALB's security group**. Add no other
  inbound rules unless you need SSH from your own IP.

**4. Copy three files to the instance** and start the app:

```bash
# from the project folder: docker-compose.yml, your .env and the deploy script
ssh ec2-user@<instance-ip> mkdir -p deal-hunter
scp docker-compose.yml .env deploy/ec2-deploy.sh ec2-user@<instance-ip>:~/deal-hunter/

# on the instance
cd ~/deal-hunter
IMAGE=123456789012.dkr.ecr.us-east-1.amazonaws.com/deal-hunter:latest ./ec2-deploy.sh
```

The script installs Docker the first time, logs in to ECR, pulls the image, starts the container and
waits for `/healthz`. Docker restarts the app after a reboot. Before you do this, set `APP_USERNAME`
and `APP_PASSWORD` in `.env`.

**5. Add HTTPS with an Application Load Balancer.**
1. In ACM, request a certificate for your domain (same region) and validate it with DNS.
2. Create a target group: protocol HTTP, port 8080, target type Instance, health check path `/healthz`
   (success code 200). Register the instance.
3. Create an internet-facing ALB in at least two subnets, with a security group that allows 80 and 443 from anywhere.
4. Listener 443 (HTTPS): choose the ACM certificate and forward to the target group.
5. Listener 80 (HTTP): redirect to HTTPS (301).
6. Raise the ALB idle timeout to 300 seconds, because a hunt streams progress for a while.
7. In Route 53, add an alias record from your domain to the ALB.

Check it: `curl -i https://your.domain/healthz` should return `200` and `{"status":"ok"}`.

**Updating:** run `./deploy/push-to-ecr.sh` again, then `./ec2-deploy.sh` on the instance.

**Backups:** deal memory is in the Docker volume `deal-hunter_deal_data` on the instance's EBS disk.
Snapshot the volume on a schedule (AWS Backup or Data Lifecycle Manager).

## Security notes

- The dashboard sits behind a login whenever `APP_USERNAME` and `APP_PASSWORD` are set. Without them
  anyone who can reach `/app/` can spend your API credits and approve alerts; the app logs a warning at startup.
- `.env` is git-ignored and excluded from the Docker image. Pass secrets at runtime.
- Credentials are redacted from the live log panel, and error messages shown in the browser are generic.
- Links from scraped feeds are only followed or shown if they are `http(s)`; text from feeds and
  models is escaped before it is displayed.
- Neural-network weights are loaded with `weights_only=True`, so a tampered file cannot run code.
- Responses carry `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` and `Permissions-Policy`,
  plus `Strict-Transport-Security` when the request arrived over HTTPS. The landing page also has a
  strict Content-Security-Policy. API docs are switched off.
- The container runs as a non-root user. Plain HTTP is used only between the load balancer and the
  instance (locked down by the security group) and for the container's own loopback health check.

## Testing

```bash
uv run pytest -q
```

The tests are offline: the planner, ensemble, memory, messaging and web layer run against fakes, with
no live model or network calls.

## Known limitations

- The fine-tuned specialist and neural network need infrastructure this repo does not provision (a Modal
  deployment, trained weights). The system works and reports its confidence honestly with the frontier pricer alone.
- Without a Pushover account, approved alerts are logged instead of delivered.
- The scanner and critic prompts are tuned for the DealNews feed structure.
- State lives in a local SQLite file, so run a single app instance per volume.
