import pandas as pd
import plotly.express as px
import streamlit as st
from ui import api, chart, fmt, metrics, table

from backend.schema import C, Y


def active(f):
    src = "simulation" if f["source"] == "simulation" else "dataset"
    return next(
        (
            r
            for r in api("models")
            if r["active_status"]
            and r["dataset_source"] == src
            and (f["source"] != "live_rover" or r["live_validated"])
        ),
        None,
    )


def importance(f):
    m = active(f)
    if not m:
        st.info("No compatible active model.")
        return
    imp = m["metrics"]["importance"]
    st.caption(
        m["model_name"] + " · Selected features: " + ", ".join(m["metrics"]["features"])
    )
    if imp:
        d = pd.Series(imp).sort_values().tail(12)
        chart(
            px.bar(
                x=d.values,
                y=d.index,
                orientation="h",
                labels={"x": "Tree feature importance", "y": "Feature"},
            ),
            320,
        )
    else:
        st.info("This estimator does not expose tree feature importance.")


def evaluation(f):
    src = "simulation" if f["source"] == "simulation" else "dataset"
    models = [m for m in api("models") if m["dataset_source"] == src]
    a, b, c = st.tabs(["Evaluation", "Dataset workspace", "Historical Phase-1 results"])
    with a:
        if models:
            d = pd.DataFrame(
                [
                    dict(
                        model=m["model_name"],
                        version=m["model_version"][:8],
                        **{
                            k: m["metrics"][k]
                            for k in [
                                "accuracy",
                                "precision",
                                "recall",
                                "f1",
                                "f2",
                                "auc",
                            ]
                        },
                    )
                    for m in models
                ]
            )
            chart(
                px.bar(
                    d,
                    x="version",
                    y=["accuracy", "precision", "recall", "f1", "f2"],
                    hover_data=["model"],
                    barmode="group",
                )
            )
            table(d)
            choice = st.selectbox(
                "Model version",
                [m["model_id"] for m in models],
                format_func=lambda i: next(
                    m["model_name"]
                    + " · "
                    + i[:8]
                    + (" · Active" if m["active_status"] else "")
                    for m in models
                    if m["model_id"] == i
                ),
            )
            m = next(m for m in models if m["model_id"] == choice)
            mm = m["metrics"]
            st.caption(
                f"Trained {m['training_date']} · Source {src} · Plant grouping {m['configuration']['grouped']}"
            )
            a1, b1, c1 = st.columns(3)
            with a1:
                st.write("Confusion matrix")
                chart(
                    px.imshow(
                        mm["confusion"],
                        text_auto=True,
                        x=[C, Y],
                        y=[C, Y],
                        labels=dict(x="Predicted", y="Actual"),
                        color_continuous_scale="Greens",
                    ),
                    240,
                )
            with b1:
                st.write("ROC curve")
                chart(
                    px.line(
                        x=mm["roc"][0],
                        y=mm["roc"][1],
                        labels={"x": "False positive rate", "y": "Recall"},
                    ),
                    240,
                )
            with c1:
                st.write("Precision–recall")
                chart(
                    px.line(
                        x=mm["pr"][0],
                        y=mm["pr"][1],
                        labels={"x": "Recall", "y": "Precision"},
                    ),
                    240,
                )
            with st.expander("Training configuration and grouped validation"):
                st.json(
                    m["configuration"]
                    | {
                        "cross_validation_f1": mm["group_cv_f1"],
                        "evaluation_records": mm["evaluation_rows"],
                    }
                )
            live = src == "dataset" and st.checkbox(
                "I independently validated this model for live rover reflectance"
            )
            if st.button("Activate selected model"):
                api(
                    "models/activate", "POST", dict(model_id=choice, validate_live=live)
                )
                st.rerun()
            st.download_button(
                "Export model bundle",
                api("models/" + choice + "/export", raw=True),
                choice + ".joblib",
            )
        else:
            st.info(
                "Upload a labelled reflectance dataset and train models to see evaluation results."
            )
    with b:
        file = st.file_uploader("Reflectance CSV · 8 MB maximum", type="csv")
        if file:
            try:
                if file.size > 8_000_000:
                    raise ValueError("8 MB limit")
                df = pd.read_csv(file)
                file.seek(0)
                table(df.head())
                st.caption(
                    f"{len(df)} rows · {int(df.isna().sum().sum())} missing cells"
                )
            except Exception as e:
                st.error(str(e))
                return
            cols = list(df)
            plant = st.selectbox(
                "Plant identifier",
                [""] + cols,
                index=(cols.index("plant_id") + 1 if "plant_id" in cols else 0),
            )
            label = st.selectbox(
                "Condition column (optional for inference)",
                [""] + cols,
                index=cols.index("label") + 1 if "label" in cols else 0,
            )
            if not plant:
                st.warning(
                    "No plant ID selected. Repeated observations can leak between splits."
                )
            if st.button("Validate and import CSV"):
                st.json(
                    api(
                        "datasets/upload",
                        "POST",
                        files={"file": (file.name, file.getvalue(), "text/csv")},
                        data={"plant": plant, "label": label},
                    )
                )
        datasets = api("datasets")
        if datasets:
            d = st.selectbox(
                "Training dataset",
                datasets,
                format_func=lambda d: d["name"] + " · " + d["id"][:8],
            )
            st.caption(
                d["warning"] or "Plant identifiers retained during grouped splits."
            )
            with st.form("train"):
                a1, b1, c1 = st.columns(3)
                trees = a1.number_input("Trees", 5, 400, 60)
                depth = b1.number_input("Max depth", 1, 15, 4)
                rate = c1.number_input("Learning rate", 0.001, 1.0, 0.08)
                svm = a1.number_input("SVM C", 0.01, 1000.0, 1.0)
                selected = b1.number_input("Selected features", 1, 20, 17)
                seed = c1.number_input("Training seed", 0, 999999, 42)
                smooth = st.checkbox("Savitzky–Golay smoothing", True)
                if st.form_submit_button("Train all three models"):
                    with st.spinner(
                        "Fitting models and evaluating independent plant groups…"
                    ):
                        result = api(
                            "models/train",
                            "POST",
                            body=dict(
                                dataset_id=d["id"],
                                trees=trees,
                                depth=depth,
                                learning_rate=rate,
                                svm_c=svm,
                                selected=selected,
                                seed=seed,
                                smooth=smooth,
                            ),
                        )
                    st.success(
                        "Trained "
                        + str(len(result["model_ids"]))
                        + " models. Select Dataset mode to compare."
                    )
            if st.button("Predict uploaded records"):
                st.json(api("datasets/" + d["id"] + "/predict", "POST"))
    with c:
        st.caption("Reported project results from the original research.")
        table(
            [
                {"Algorithm": k, "Reported accuracy": v}
                for k, v in [
                    ("SVM", "81.21%"),
                    ("Random Forest", "82.55%"),
                    ("XGBoost", "82.81%"),
                ]
            ]
        )


def explain(f):
    st.subheader("Global feature importance")
    importance(f)
    st.subheader("Individual prediction")
    rr = api("predictions", params=f | {"limit": 100})
    if rr:
        sel = st.selectbox("Sample", [r["sample_id"] for r in rr])
        result = api("explain/" + sel)
        if result.get("contributions"):
            s = pd.Series(result["contributions"]).sort_values()
            chart(
                px.bar(
                    x=s.values,
                    y=s.index,
                    orientation="h",
                    color=s.values > 0,
                    labels={"x": "SHAP contribution", "y": "Feature"},
                )
            )
        st.caption(result["message"])


def learn(f):
    p = {"source": f["source"]}
    t = api("threshold/current", params=p)
    cfg = t["configuration"]
    h = api("threshold/history", params=p)
    latest = h[0] if h else {}
    metrics(
        [
            ("Active threshold", fmt(t["threshold"])),
            ("Initial", fmt(cfg["initial"])),
            ("Verified labels", t["verified"]),
            ("Eligible records", t["eligible"]),
        ]
    )
    st.caption(
        f"Model {t['model_version'] or 'unavailable'} · Objective {cfg['objective'].upper()} · Scheduled learning {'on' if cfg['automatic'] else 'off'}"
    )
    if latest:
        st.caption(
            f"Last batch {latest['timestamp']} · {latest['update_status']} · Previous threshold {latest['previous_threshold']:.2f}"
        )
    a, b, c = st.tabs(
        ["Learning workspace", "Learning settings", "Historical prototype"]
    )
    with a:
        if st.button("Run optimization", type="primary"):
            st.session_state["last_action"] = api("threshold/optimize", "POST", p)
            st.rerun()
        if latest:
            st.write(
                latest["update_status"].capitalize()
                + " · "
                + latest["rejection_reason"]
            )
            if latest["candidate_threshold"] is not None:
                st.write("Candidate threshold", latest["candidate_threshold"])
            if latest["update_status"] == "proposed" and st.button(
                "Validate on held-out plants"
            ):
                api(
                    "threshold/validate",
                    "POST",
                    p | {"threshold_id": latest["threshold_id"]},
                )
                st.rerun()
            if latest["update_status"] == "validated" and st.button(
                "Apply validated threshold"
            ):
                api(
                    "threshold/validate",
                    "POST",
                    p | {"threshold_id": latest["threshold_id"], "apply": True},
                )
                st.rerun()
            if latest["curve"]:
                chart(
                    px.line(
                        pd.DataFrame(latest["curve"]),
                        x="threshold",
                        y=["precision", "recall", "f2"],
                    )
                )
            if latest["after_metrics"]:
                comparisons = pd.DataFrame(
                    [
                        {"stage": s, **latest[s + "_metrics"]}
                        for s in ("before", "after")
                    ]
                )
                chart(
                    px.bar(
                        comparisons,
                        x="stage",
                        y=["accuracy", "recall"],
                        barmode="group",
                    )
                )
                table(comparisons)
                for col, s in zip(st.columns(2), ("before", "after")):
                    with col:
                        st.write(s.capitalize() + " validation")
                        chart(
                            px.imshow(
                                latest[s + "_metrics"]["confusion"],
                                text_auto=True,
                                x=[C, Y],
                                y=[C, Y],
                                color_continuous_scale="Greens",
                            ),
                            230,
                        )
        if t["version"] != "initial" and st.button("Roll back threshold"):
            api("threshold/rollback", "POST", p)
            st.rerun()
        st.subheader("Threshold simulator")
        sc = st.slider("Example stress score", 0.0, 1.0, 0.25)
        v = st.slider("Preview threshold", 0.0, 1.0, float(t["threshold"]))
        st.write("Preview classification", Y if sc >= v else C)
        if h:
            hist = pd.DataFrame(h).astype(
                {"approved_threshold": "float64", "previous_threshold": "float64"}
            )
            chart(
                px.line(
                    hist.sort_values("timestamp"),
                    x="timestamp",
                    y=["previous_threshold", "approved_threshold"],
                    markers=True,
                )
            )
            table(hist.drop(columns=["curve"]))
    with b:
        with st.form("learning-cfg"):
            fields = dict(cfg)
            cols = st.columns(3)
            for i, (k, val) in enumerate(cfg.items()):
                target = cols[i % 3]
                if k == "objective":
                    opts = ["accuracy", "precision", "recall", "f1", "f2"]
                    fields[k] = target.selectbox(k, opts, index=opts.index(val))
                elif isinstance(val, bool):
                    fields[k] = target.checkbox("Scheduled batch learning", val)
                else:
                    fields[k] = target.number_input(
                        k.replace("_", " ").capitalize(), value=val, key="learn-" + k
                    )
            if st.form_submit_button("Save learning settings"):
                api("threshold/config", "POST", p, body=fields)
                st.rerun()
    with c:
        st.caption(
            "Historical synthetic prototype · 240 learning records · 200 independent test samples · threshold 0.50 → 0.10"
        )
        table(
            pd.DataFrame(
                {
                    "Metric": [
                        "Accuracy",
                        "Recall",
                        "Precision",
                        "F2",
                        "Missed stress",
                        "False alerts",
                    ],
                    "Before": ["72.50%", "45.00%", "100%", "50.56%", "55", "0"],
                    "After": ["85.50%", "76.00%", "93.83%", "79.00%", "24", "5"],
                }
            )
        )
