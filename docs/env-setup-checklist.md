# External access checklist

The offline tests have no account or paid-service prerequisites. Complete these
items before running real evaluation or publishing.

- [ ] **Windows host** — Authorize WSL 2 with a Linux distribution and Docker
  Desktop's Linux-container integration. Confirm virtualization, reboot approval
  if required, and adequate CPU, memory and disk allocation. Use a Linux home
  directory for both Git repositories.
- [ ] **Dataset** — Sign in to [Hugging Face](https://huggingface.co/datasets/google/physical-engineerings-last-exam),
  review the gated terms and request access. Once approved, provide a read-only
  `HF_TOKEN` through the evaluator's environment. Never put a value in source,
  screenshots, trace files or the writeup.
- [ ] **Model billing** — Obtain approval for the GCP project, Vertex AI access,
  quota, model terms and maximum spend. Authenticate application-default
  credentials on the evaluation host. Alternatively arrange a compatible proxy
  serving the same sponsored IDs. Supply `MODEL_PROXY_URL` and `MODEL_PROXY_KEY`
  to the kit only. Restrict proxy access to the evaluation host and containers.
- [ ] **Judge** — Approve judge costs. Confirm the proxy's judge route or supply
  `JUDGE_BASE_URL` with `JUDGE_API_KEY` together. Pin `JUDGE_MODEL` across runs.
  A proxy accessible only on loopback may be unreachable from Docker.
- [ ] **Publishing** — Confirm authority to release the code, permitted output
  files, figures and CC BY 4.0 writeup. Review the dataset agreement and remove
  credentials or private source material from the publication workflow.
  If an export is unsafe, correct the harness, rerun and export again.
- [ ] **Accounts** — Verify the GitHub destination, public visibility and push
  permissions. Complete Kaggle account or identity verification, team setup,
  competition enrollment and rule acceptance with the account owner.

Proceed to the [delivery checklist](github-delivery-checklist.md) once authorized.
