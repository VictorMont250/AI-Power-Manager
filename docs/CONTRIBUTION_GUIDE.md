# Contribution Guide

## Smart Home AI Agent

AI-powered smart home agent for intelligent control, automation, and optimization of household electronics.

## Team Workflow

⚠️ **Important Rules**

- Do **not** work directly on the `main` branch.
- Always create a feature branch for your work.
- Keep your branch updated with the latest changes from the repository.
- Submit your changes through a Pull Request (PR).
- At least one team member should review your code before merging.

---

## 1. Fork the Repository

1. Open the GitHub repository.
2. Click **Fork**.
3. Select your GitHub account.

This creates your own copy of the project.

## 2. Clone Your Fork

```bash
git clone https://github.com/YOUR_USERNAME/smart-home-ai-agent.git
cd smart-home-ai-agent
```

## 3. Add the Original Repository as Upstream

```bash
git remote add upstream https://github.com/VictorMont250/AI-Power-Manager.git
```

Verify remotes:

```bash
git remote -v
```

## 4. Create a Feature Branch

Always create a branch before making changes.

```bash
git checkout -b feature/device-control
```

Example branch names:

```text
feature/login
feature/device-control
feature/dashboard
bugfix/sensor-error
```

## 5. Pull Latest Changes

Before starting work:

```bash
git checkout main
git pull upstream main
```

Update your feature branch:

```bash
git checkout feature/device-control
git merge main
```

## 6. Make Changes

Edit files and test your code.

Check modified files:

```bash
git status
```

## 7. Commit Your Changes

Stage files:

```bash
git add .
```

Commit changes:

```bash
git commit -m "Add device control functionality"
```

### Good Commit Messages

```text
Add user authentication
Fix thermostat API bug
Update project documentation
Improve AI decision logic
```

### Avoid

```text
Update
Fix stuff
Changes
Test
```

## 8. Push Changes

Push your branch to your GitHub fork:

```bash
git push origin feature/device-control
```

## 9. Create a Pull Request

1. Open your fork on GitHub.
2. Click **Compare & Pull Request**.
3. Add a clear title and description.
4. Submit the Pull Request.
5. Wait for review and approval.
6. Merge only after approval.

## 10. Keeping Your Branch Updated

Sync your local repository:

```bash
git checkout main
#no fork
git pull origin main
#fork
git pull upstream main


```

Update your branch:

```bash
git checkout feature/device-control
git merge main
```

Push updates:

```bash
git push origin feature/device-control
```

## Useful Git Commands

Check status:

```bash
git status
```

View commit history:

```bash
git log --oneline
```

View branches:

```bash
git branch
```

Switch branches:

```bash
git checkout branch-name
```

Delete local branch:

```bash
git branch -d branch-name
```

## Project Structure

```text
smart-home-ai-agent/
│
├── src/
├── models/
├── data/
├── docs/
├── tests/
└── README.md
```

## Team Communication

- Discuss major changes before implementation.
- Create an issue before working on large features.
- Use Pull Requests for all code contributions.
- Keep commits small and meaningful.
- Review teammates' code respectfully and constructively.

This workflow helps keep the `main` branch stable while allowing multiple team members to work on features simultaneously.
