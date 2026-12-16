# Deploy Flow Atlas on Oracle Always Free

This guide uses one Oracle Cloud Ampere A1 VM and the existing Docker Compose deployment. Follow the [production runbook](production-runbook.md) for the launch checks, monitoring, backups, and release procedure.

## 1. Create the VM

In the Oracle Cloud console, create an **Always Free eligible** Ubuntu Ampere A1 instance in your account's home region. A single VM using up to the current Always Free A1 allowance is sufficient for this deployment. Give it a public IPv4 address and add your SSH public key. Keep the private key on your computer.

In its VCN security list or network security group, permit inbound TCP 80 and 443 from the internet, and TCP 22 only from your own IP address. Check the Ubuntu host firewall as well. Do not expose Streamlit's port 8501.

Oracle may have no A1 capacity in a chosen availability domain, and idle Always Free instances may be reclaimed. Confirm the shape, boot volume, and any other selected resources show **Always Free eligible** before creating them. See [Oracle's current limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).

## 2. Set up the host

Connect with `ssh ubuntu@YOUR_VM_IP`. Install Docker Engine and its Compose plugin using [Docker's Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/), then verify `sudo docker compose version`. Install Git and a TLS certificate client from Ubuntu's official packages.

Clone the public repository on the VM:

```bash
git clone https://github.com/horpeazy/flow-atlas.git
cd flow-atlas
mkdir -p chroma_db_n8n runtime deploy/certs
```

From your local project directory, transfer the existing 326 MB documentation index. Replace the IP and remote path:

```bash
rsync -av --progress chroma_db_n8n/ ubuntu@YOUR_VM_IP:~/flow-atlas/chroma_db_n8n/
```

Verify that `chroma_db_n8n/active_index.json` and `chroma_db_n8n/chroma.sqlite3` are present on the VM. The index is intentionally absent from GitHub.

## 3. Configure DNS, TLS, and secrets

Point a domain or subdomain at the VM's public IP. A free DNS name can work; the name must resolve publicly so a certificate authority can validate it. Obtain a certificate for that exact name and place its `fullchain.pem` and `privkey.pem` in `deploy/certs/` on the VM. Arrange certificate renewal and reload nginx after renewal. Keep the private key out of Git.

On the VM, copy `.env.production.example` to `.env.production`. Set `PUBLIC_DOMAIN`, `PUBLIC_BASE_URL`, `OPENAI_API_KEY`, and a new `PROD_CLIENT_KEY_SECRET` from `openssl rand -hex 32`. Restrict `.env.production` to the host administrator. Set an OpenAI provider-side spending limit; the application's budget is an estimate. Never put the filled environment file or API key in GitHub.

Give the container user access to the persistent directories **on the VM**:

```bash
sudo chown -R 10001:10001 runtime chroma_db_n8n
```

## 4. Launch and check

From `~/flow-atlas` on the VM:

```bash
sudo docker compose --env-file .env.production config --quiet
sudo docker compose --env-file .env.production up -d --build
sudo docker compose --env-file .env.production ps
curl --fail --silent --show-error https://YOUR_DOMAIN/_stcore/health
```

Open the site and complete the behavior, rate-limit, cost, security, and recovery checks in the [production runbook](production-runbook.md). The health endpoint alone does not prove that the index or answers work.
