# Derivatives — Streamlit apps

Public deployment mirror of four interactive Streamlit applications on financial derivatives,
served on Streamlit Community Cloud. The code under `streamlit_app/`, `backend/` and `.streamlit/`
is synced from the development repository: do not edit it here.

| App | Entrypoint | Live |
|---|---|---|
| Options & Greeks | `streamlit_app/options_greeks/app.py` | https://thomas4390-derivatives-streamlit-appoptions-greeksapp-9zgylk.streamlit.app/ |
| Calibration (Heston, Bates, Merton, GARCH) | `streamlit_app/calibration/app.py` | https://derivatives-7z5frsqdg9b9crkzrduynn.streamlit.app/ |
| Monte-Carlo simulation | `streamlit_app/simulation/app.py` | https://derivatives-rtus5u2zumfxvfmnwepscu.streamlit.app/ |
| Structured-note replication | `streamlit_app/replication/app.py` | https://thomas4390-derivatives-replication.streamlit.app/ |

## Run locally

```bash
git clone https://github.com/Thomas4390/derivatives.git && cd derivatives
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app/replication/app.py   # or any entrypoint above
```

Each app reads the `requirements.txt` next to its `app.py`. They pin the Rust accelerators
`replication_kernels` and `derivatives_rs` as portable Linux x86-64 wheels from the
[releases](https://github.com/Thomas4390/derivatives/releases). On other platforms, drop those two
lines: the apps fall back to their Numba kernels.

## License

[MIT License](LICENSE) - Free for educational use
