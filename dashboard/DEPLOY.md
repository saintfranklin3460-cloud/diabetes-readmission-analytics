# Dashboard Deployment

## Streamlit Community Cloud

1. Push this repository to GitHub and ensure `main` is the selected branch.
2. Open https://share.streamlit.io/.
3. Select **New app**.
4. Choose this repository and the `main` branch.
5. Set **Main file path** to `dashboard/app.py`.
6. Open **Advanced settings** and set **Python version** to **3.11** before deploying.
7. Streamlit Cloud will install [dashboard/requirements.txt](requirements.txt).
8. No secrets are required.
9. Copy the public URL shown after the app is ready.

Redeploy after re-running Module 4:

```bash
make dashboard-assets
git add dashboard/assets
git commit -m "Refresh dashboard assets"
git push origin main
```

## Hugging Face Spaces fallback

1. Create a new Hugging Face Space with the Streamlit SDK.
2. Copy [dashboard/README.md](README.md) to the repository root as `README.md`.
3. Set the entrypoint to `dashboard/app.py`.
4. Add [dashboard/requirements.txt](requirements.txt) at the repository root as `requirements.txt`.
5. Push the repository and open the generated Space URL.

The front matter in `dashboard/README.md` contains the required Streamlit SDK settings.

## Troubleshooting

- `ModuleNotFoundError: No module named 'plotly'`: check the dependency-install section
  of the Cloud build log. If it reports Python 3.14 and a pandas build error, the
  Plotly import error is downstream of the failed dependency installation. In the
  app's settings, select Python 3.11, save, and reboot/redeploy the app. The pinned
  pandas, NumPy, scikit-learn, and joblib versions are intentional so the saved
  Module 4 model remains compatible.
- Other dependency error: confirm Cloud is using `dashboard/requirements.txt` and
  Python 3.11.
- Pickle or scikit-learn warning: confirm scikit-learn 1.5.2 and joblib 1.4.2 are installed.
- Stale metrics: rerun `make dashboard-assets`, commit `dashboard/assets`, and redeploy.
- App asleep after inactivity: open the public URL before a presentation.
