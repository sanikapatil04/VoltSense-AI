# VoltSense AI — AWS Deployment Guide

> **Important:** This is a **planned / reference deployment guide only** — VoltSense AI
> is not currently deployed to AWS. Do not deploy to paid AWS services without explicit approval.
> The local SQLite development setup and Docker Compose setup remain the working configurations.

---

## Architecture

```
Internet → ALB → EC2 (or ECS Fargate) → FastAPI container
                                       → PostgreSQL (RDS or Docker)
                                       → MLflow (optional)
S3 (model artifacts, DVC remote)
```

---

## Option A — EC2 with Docker Compose

### Prerequisites

- AWS account, IAM user with EC2 + S3 + RDS permissions.
- EC2 instance: t3.medium (minimum), Ubuntu 22.04 LTS.
- Security group: allow ports 22 (SSH), 80, 443, 8000, 5432 (internal only).

### Steps

```bash
# 1. Launch EC2, SSH in
ssh -i your-key.pem ubuntu@<ec2-public-ip>

# 2. Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker ubuntu

# 3. Clone repository
git clone https://github.com/sanikapatil04/VoltSense-AI.git
cd VoltSense-AI

# 4. Set environment variables
cp .env.example .env
# Edit .env with RDS endpoint, strong passwords, etc.

# 5. Start services
docker compose -f infra/docker-compose.yml up -d

# 6. Apply migrations
docker compose -f infra/docker-compose.yml exec api \
  sh -c "cd /app/backend && alembic upgrade head"

# 7. Seed database
docker compose -f infra/docker-compose.yml exec api \
  python /app/scripts/seed_db.py
```

---

## Option B — ECS Fargate

### Push image to ECR

```bash
aws ecr create-repository --repository-name voltsense-api
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -f infra/Dockerfile.api -t voltsense-api .
docker tag voltsense-api:latest <account>.dkr.ecr.us-east-1.amazonaws.com/voltsense-api:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/voltsense-api:latest
```

Then create an ECS cluster, task definition, and service using the ECR image.

---

## S3 Model Artifact Storage

```bash
# Configure DVC remote
dvc remote add -d s3remote s3://your-bucket/voltsense-dvc

# Push data and model artifacts
dvc push

# In CI/CD, pull before training
dvc pull
```

Set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` as GitHub Secrets (never in code).

---

## PostgreSQL Options

**Option 1: RDS PostgreSQL** (managed, recommended for production)
```
DATABASE_URL=postgresql://user:password@your-rds-endpoint:5432/voltsense
```

**Option 2: Docker on EC2** (for development/small-scale)
```
DATABASE_URL=postgresql://voltsense_user:changeme@postgres:5432/voltsense
```

---

## Environment Variables (production)

| Variable | Description |
|---|---|
| `DATABASE_URL` | Full PostgreSQL connection string |
| `SECRET_KEY` | Random 32+ char secret |
| `APP_ENV` | `production` |
| `LOG_LEVEL` | `INFO` |
| `CORS_ORIGINS` | Comma-separated allowed origins |
| `AWS_ACCESS_KEY_ID` | For S3/DVC — set in Secrets Manager |
| `AWS_SECRET_ACCESS_KEY` | For S3/DVC — set in Secrets Manager |

**Never commit real credentials.** Use AWS Secrets Manager or SSM Parameter Store.

---

## Security Groups

| Port | Source | Purpose |
|---|---|---|
| 22 | Your IP only | SSH admin |
| 8000 | ALB security group | FastAPI |
| 5432 | App security group | PostgreSQL |
| 80/443 | 0.0.0.0/0 | HTTP/HTTPS via ALB |

---

## Deployment Verification

```bash
# Health check
curl http://your-domain/health

# Expected response:
# {"status":"ok","db_connected":true,"soh_model_loaded":true,"simulation_ready":true}

# API docs
# http://your-domain/docs
```

---

## Estimated Costs (reference only)

| Component | Approx. monthly |
|---|---|
| EC2 t3.medium (on-demand) | ~$30 |
| RDS db.t3.micro PostgreSQL | ~$15 |
| S3 (< 5 GB) | < $1 |
| **Total** | **~$46/month** |

Costs vary by region and usage. Use Reserved Instances for production savings.
