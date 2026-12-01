# 🌐 How to Publish Carnatic Raga AI Online for Free

This guide outlines three completely free ways to host and share your Carnatic Raga AI with anyone in the world.

---

## Option 1: Instant Public HTTPS Link (Using Cloudflare Tunnel)
*(Zero setup, live in 10 seconds, runs straight from your computer)*

The repository already includes `cloudflared.exe`. This establishes an encrypted tunnel from Cloudflare's edge network straight to your local web server without requiring port forwarding, router configuration, or static IPs.

### Step-by-Step:
1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd C:\Users\avspr\.gemini\antigravity\scratch\carnatic-raga-ai
   ```
2. Make sure your local web app is running:
   ```powershell
   python web_app.py 8080
   ```
3. Open a second PowerShell tab and run:
   ```powershell
   .\cloudflared.exe tunnel --url http://127.0.0.1:8080
   ```
4. Look at the terminal output for the line:
   ```
   https://your-unique-subdomain.trycloudflare.com
   ```
5. **Open that HTTPS link on any smartphone, tablet, or friend's computer anywhere in the world!**
   > [!NOTE]
   > Because Cloudflare gives you a valid public SSL (`https://`), web browsers on iPhones, Androids, and laptops will allow microphone recording permissions immediately!

---

## Option 2: 24/7 Cloud Hosting on Hugging Face Spaces (100% Free Forever)
*(Best for a permanent URL that stays online even when your PC is turned off)*

Hugging Face Spaces provides a free tier with **2 vCPUs and 16 GB RAM** for containerized AI apps.

### Step-by-Step:
1. **Create an Account**: Go to [huggingface.co](https://huggingface.co) and sign up (free).
2. **Create New Space**:
   - Click your profile icon -> **New Space**.
   - Space name: `carnatic-raga-ai`
   - License: `mit` or `apache-2.0`
   - Select **Docker** as the Space SDK (choose "Blank").
   - Space Hardware: **CPU Basic (Free - 2 vCPU, 16GB RAM)**.
   - Visibility: **Public**.
   - Click **Create Space**.
3. **Upload Files**:
   - You can push via Git or directly upload files in the browser:
     - `Dockerfile` (already included in this repository)
     - `requirements.txt` (already included)
     - `web_app.py`
     - `carnatic_ai/` directory (contains theory, pitch tracker, gamaka engine, identifier, and trained empirical models).
4. Hugging Face will automatically build the container and deploy it at:
   ```
   https://huggingface.co/spaces/<your-username>/carnatic-raga-ai
   ```
   Your app will have a clean, embeddable permanent link with SSL.

---

## Option 3: Render.com Web Service (Free Tier)
*(Great alternative for Git-triggered continuous deployments)*

1. Push your project to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Carnatic Raga AI with 144-D PCDD Combo Engine"
   git branch -M main
   git remote add origin https://github.com/<your-username>/carnatic-raga-ai.git
   git push -u origin main
   ```
2. Go to [render.com](https://render.com) and create a free account.
3. Click **New +** -> **Web Service**.
4. Connect your GitHub repository.
5. Choose **Docker** as the environment (Render reads our `Dockerfile` automatically).
6. Select the **Free** instance type.
7. Click **Deploy Web Service**.
8. Render will give you a public URL like:
   ```
   https://carnatic-raga-ai.onrender.com
   ```

---

## 🔒 Why HTTPS Matters for Singing / Audio Input
Modern web browsers (Chrome, Safari, iOS Safari, Firefox) strictly enforce **MediaDevices Web API security**: they will block microphone access if a website is loaded over insecure HTTP (`http://`), unless it is `localhost`. 

All three options above automatically furnish free SSL certificates (`https://`), ensuring smooth microphone recording on any smartphone or browser!
