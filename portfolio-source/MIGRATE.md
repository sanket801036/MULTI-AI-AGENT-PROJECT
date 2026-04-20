# 🚀 Migrate Portfolio to sanket801036/portfolio

The full portfolio source lives in this `portfolio-source/` folder. Follow
these steps **on your local machine** (your laptop, not the sandbox) to push
everything into your new `sanket801036/portfolio` repo and deploy it live.

## Step 1 — Get the files

```bash
# Clone your empty portfolio repo
git clone https://github.com/sanket801036/portfolio.git
cd portfolio

# Pull the portfolio source from the multi-ai-agent-project branch
git remote add source https://github.com/sanket801036/multi-ai-agent-project.git
git fetch source claude/create-portfolio-repo-XjmiP
git checkout source/claude/create-portfolio-repo-XjmiP -- portfolio-source

# Move everything from portfolio-source/ into the repo root
mv portfolio-source/.github .
mv portfolio-source/.gitignore .
mv portfolio-source/* .
rm -rf portfolio-source

# Remove the temp remote
git remote remove source
```

## Step 2 — Install & test locally

```bash
npm install
npm run dev    # open http://localhost:5173 in your browser
```

If everything looks good, build once to be sure:

```bash
npm run build
```

## Step 3 — Push to GitHub

```bash
git add .
git commit -m "feat: initial portfolio with React + Tailwind + Framer Motion"
git push -u origin main
```

## Step 4 — Enable GitHub Pages (one-time, 30 seconds)

1. Go to **https://github.com/sanket801036/portfolio/settings/pages**
2. Under **Source**, select **GitHub Actions**
3. Save

The workflow at `.github/workflows/deploy.yml` will auto-build and deploy on
every push to `main`.

## Step 5 — Open on mobile 📱

Your live portfolio will be at:

👉 **https://sanket801036.github.io/portfolio/**

Open that URL on your phone. Check the **Actions** tab on GitHub to see the
deploy progress — usually takes 1–2 minutes on the first push.

## Customising

All your resume content is in **one file** — no component hunting:

```
src/data/portfolio.ts
```

Update your name, summary, skills, experience, projects, education there and
push — GitHub Actions re-deploys automatically.

## Tech stack (2026-ready)

- React 19 + TypeScript 5
- Vite 7 (instant HMR, sub-second builds)
- Tailwind CSS 3.4
- Framer Motion (scroll + page animations)
- Lucide icons + custom SVG brand icons

## Features shipped

- Animated mesh-gradient background
- Typewriter hero that rotates your titles
- Orbiting tech chips around your avatar
- Glassmorphism cards with animated gradient borders
- Scroll-triggered section reveals
- Timeline-style experience section
- Featured-project gallery with hover effects
- Fully mobile-responsive with hamburger menu
- SEO-ready (Open Graph, meta description)
