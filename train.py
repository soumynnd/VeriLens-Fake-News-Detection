"""Train and evaluate Fake News Detection pipelines, saving the best model via joblib."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nlp_utils import WordEmbeddingVectorizer, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "fake_news_model.joblib"

LABEL_MAP = {0: "Real", 1: "Fake"}


def _normalize_label(val: object) -> int:
    """Normalize diverse dataset label formats into 0 (Real) or 1 (Fake)."""
    if isinstance(val, (int, float)) and not pd.isna(val):
        return 1 if int(val) == 1 else 0
    s = str(val).strip().lower()
    if s in {"1", "fake", "false", "unreliable", "fabricated", "hoax"}:
        return 1
    if s in {"0", "real", "true", "reliable", "legit", "legitimate"}:
        return 0
    raise ValueError(f"Unrecognized label value: {val!r}")


def _build_sample_dataset() -> pd.DataFrame:
    """Generate a balanced, realistic sample dataset when no CSV file is provided."""
    real_records: List[Tuple[str, str]] = [
        (
            "Central Bank Leaves Benchmark Interest Rate Unchanged Amid Cooling Inflation",
            "Monetary policymakers voted unanimously on Wednesday to hold the benchmark overnight lending rate steady following three consecutive months of moderating consumer price growth. Economists noted that core services inflation remains slightly above target, prompting officials to emphasize a data-dependent outlook before considering future rate adjustments.",
        ),
        (
            "Regional Transit Authority Approves Electric Bus Fleet Expansion",
            "The metropolitan transit board approved a five-year capital plan to replace forty percent of its diesel buses with battery-electric vehicles. Funding will come from a combination of federal infrastructure grants and municipal bonds, with charging depots scheduled to open at two maintenance yards next spring.",
        ),
        (
            "Phase Three Clinical Trial Shows Modest Gains for New RSV Vaccine in Older Adults",
            "Researchers published findings in a peer-reviewed medical journal reporting that a bivalent vaccine candidate reduced severe lower respiratory illness by seventy-eight percent among participants aged sixty and older. Independent safety monitors observed mostly mild injection-site reactions across the eighteen-month study.",
        ),
        (
            "National Weather Service Upgrades Coastal Flood Warning System",
            "Meteorologists announced the deployment of twenty-four additional tidal gauges along the Atlantic seaboard to improve lead times for storm surge advisories. Local emergency managers said the updated telemetry will integrate directly with county evacuation mapping portals ahead of hurricane season.",
        ),
        (
            "Semiconductor Manufacturer Breaks Ground on Water-Recycling Facility",
            "A major chipmaker began construction on an industrial water reclamation plant expected to recover up to eighty-five percent of process water used in wafer fabrication. Municipal water regulators confirmed the project meets state environmental discharge standards.",
        ),
        (
            "Senate Agriculture Committee Advances Bipartisan Rural Broadband Bill",
            "Lawmakers on the agriculture panel voted seventeen to four to forward legislation expanding low-interest loans for fiber-optic deployment in underserved farming communities. The bill now moves to the full chamber for floor debate later this quarter.",
        ),
        (
            "University Astronomers Catalog Twelve Exoplanets Orbiting Nearby Red Dwarfs",
            "Using high-resolution spectrographs in Chile, an international astronomy team confirmed twelve rocky exoplanets within one hundred light-years of Earth. Two of the worlds lie inside their stars' temperate zones, making them candidates for atmospheric follow-up observations.",
        ),
        (
            "Quarterly Trade Report Points to Steady Manufacturing Export Growth",
            "Government commerce statistics released Thursday showed industrial machinery and medical equipment exports rose three point two percent compared with the same quarter last year. Analysts attributed the increase to stabilizing supply chains and stronger demand across Southeast Asia.",
        ),
        (
            "City Council Adopts Zoning Update to Allow Accessory Dwelling Units",
            "Following six public hearings, the city council passed an ordinance permitting homeowners in single-family districts to build backyard cottages and garage conversions. Housing planners estimate the change could add roughly twelve hundred rental units over the next five years.",
        ),
        (
            "Grid Operators Detail Summer Reliability Outlook After Mild Winter",
            "Regional power grid coordinators reported sufficient reserve margins for most eastern states during peak summer air-conditioning demand, though areas experiencing rapid data center growth will rely heavily on newly commissioned battery storage and solar capacity.",
        ),
        (
            "Port Authority Automates Container Scheduling to Cut Truck Idling Times",
            "Shipping terminal operators launched an appointment-based gate system aimed at reducing highway congestion near the harbor. Early pilot data from three logistics firms showed average turnaround times fell by twenty-two minutes per haul.",
        ),
        (
            "Public School Districts Expand Dual-Enrollment Partnerships With Community Colleges",
            "State education officials reported a fourteen percent rise in high school juniors and seniors earning transferable college credits at no tuition cost. Program coordinators credited state grant funding for covering textbook and laboratory fees.",
        ),
    ]

    fake_records: List[Tuple[str, str]] = [
        (
            "SHOCKING LEAKED MEMO: Central Bank Planning Secret Overnight Cash Confiscation",
            "Anonymous insiders claim top banking elites signed a secret midnight directive to freeze every citizen's checking account next Friday and replace all paper dollars with trackable digital tokens. Mainstream media outlets have been ordered to stay silent while insiders quietly move their wealth offshore!",
        ),
        (
            "Miracle Kitchen Spice Completely Reverses Stage Four Disease in 48 Hours, Doctors Furious",
            "Big Pharma executives are scrambling to censor a retired herbalist who discovered that boiling two common pantry spices erases every chronic illness overnight. A suppressed study allegedly proved pharmaceutical giants lobbied regulators to ban this simple home remedy immediately!",
        ),
        (
            "BREAKING: Secret Satellite Network Caught Controlling Hurricane Paths With Laser Beams",
            "Viral videos shared across private forums claim orbital energy weapons steered recent tropical storms directly toward coastal cities to force mandatory evacuations and land seizures. Unverified eyewitnesses say military planes sprayed metallic dust hours before landfall!",
        ),
        (
            "Government Quietly Passes Law Making Home Vegetable Gardens Illegal Without Federal Permit",
            "A viral post warns homeowners that a hidden clause buried inside the latest spending bill authorizes federal agents to confiscate backyard tomatoes and impose ten-thousand-dollar fines on anyone growing food without corporate seed licenses!",
        ),
        (
            "EXPOSED: Tech Billionaires Installing Mind-Reading Microchips Inside Standard Electric Meters",
            "Self-proclaimed whistleblowers allege new smart utility meters emit silent ultrasonic pulses designed to monitor private household conversations and report political dissent straight to secret data bunkers!",
        ),
        (
            "URGENT WARNING: Popular Bottled Water Brands Found Containing Liquid Tracking Nanobots",
            "Chain messages circulating online insist laboratory tests performed in an undisclosed basement lab detected microscopic programmable machines inside major supermarket water bottles. Share this warning immediately before the post gets deleted forever!",
        ),
        (
            "Leaked Ballot Warehouse Footage Proves Millions of Votes Were Printed Overseas Overnight",
            "Unnamed sources claim cargo jets landed at an abandoned airfield carrying crates of pre-marked ballots destined for swing counties. Although no flight logs or court filings exist, online commentators insist the mainstream press is covering up the biggest heist in history!",
        ),
        (
            "Scientists Admit Earth's Core Stopped Spinning and Gravity Will Flip Next Month",
            "Sensationalist blogs report a secret geological summit concluded the planet's magnetic poles will violently invert in thirty days, causing oceans to wash over continents. They claim space agencies built luxury underground cities exclusively for wealthy donors!",
        ),
        (
            "Airline Whistleblower Reveals Passenger Jets Secretly Spray Sleep Chemicals Over Major Cities",
            "An unverified social media thread claims commercial aircraft carry hidden tanks filled with sedative aerosols released at cruising altitude to keep citizens docile and compliant. No aviation mechanics or flight records corroborate the allegation.",
        ),
        (
            "Shocking Discovery: Common Smartphone Chargers Secretly Drain Your Bank Account Over WiFi",
            "Viral alerts warn consumers to unplug every wall adapter immediately because newly manufactured USB cables supposedly contain hidden transmitters that steal banking passwords while your phone rests on a nightstand!",
        ),
        (
            "Secret Treaty Hands National Parks Over to Foreign Mining Conglomerate",
            "Outrageous rumors spreading online allege diplomats signed away Yellowstone and Yosemite behind closed doors in exchange for undisclosed energy loans. Official park service schedules remain unchanged, yet viral posts demand immediate panic!",
        ),
        (
            "Doctors Speechless: Drinking Salted Lemon Water at Midnight Melts Thirty Pounds in One Week",
            "Paid celebrity impersonator ads claim an ancient Himalayan salt trick resets metabolism instantly without diet or exercise. The site urges readers to enter credit card details before regulators shut down the secret formula forever!",
        ),
    ]

    # Expand with realistic topic/style variations so the split has ample training diversity
    real_templates = [
        (
            "{topic} Agency Releases Annual Compliance and Budget Audit",
            "According to an official report published Tuesday by the {topic} oversight board, operational expenditures aligned within two percent of congressional appropriations. Independent auditors reviewed procurement contracts, staffing levels, and regional grant disbursements before submitting recommendations to lawmakers.",
        ),
        (
            "Researchers Publish Multi-Year Study on {topic} Infrastructure Resilience",
            "Engineers and policy analysts from three public universities analyzed ten years of municipal records regarding {topic} performance. Their peer-reviewed findings suggest preventive maintenance lowers emergency repair costs by nearly thirty percent over a decade.",
        ),
        (
            "Bipartisan Working Group Proposes Updated Standards for {topic} Reporting",
            "Legislators introduced draft guidelines on Monday requiring standardized public disclosures across {topic} programs. Industry associations and consumer advocates welcomed the sixty-day public comment period before final rules are drafted.",
        ),
        (
            "Quarterly Review Highlights Steady Workforce Gains in {topic} Sector",
            "Labor statistics compiled by the national statistical office indicate employment across {topic} roles grew modestly during the second quarter. Training directors attributed hiring stability to expanded apprenticeship partnerships with technical institutes.",
        ),
        (
            "Municipal Officials Open Public Portal Tracking {topic} Capital Projects",
            "City planners unveiled an interactive dashboard allowing residents to monitor construction timelines, contractor bids, and inspection milestones for local {topic} upgrades. Officials noted quarterly updates will reflect verified engineering milestones.",
        ),
        (
            "International Panel Agrees on Updated Safety Benchmarks for {topic}",
            "Delegates representing twenty-eight countries concluded a four-day technical conference by adopting revised testing protocols for {topic} systems. Regulatory agencies plan to phase in the voluntary benchmarks over the next eighteen months.",
        ),
        (
            "Nonprofit Audit Confirms High Grant Utilization Across Rural {topic} Clinics",
            "A fiscal review released Thursday found ninety-four percent of philanthropic funds allocated to regional {topic} services reached direct community operations. Board members scheduled public town halls to gather feedback on next year's priorities.",
        ),
        (
            "Court Upholds Existing Regulatory Framework for {topic} Licensing",
            "An appellate panel issued a unanimous opinion Wednesday affirming that state agencies acted within statutory authority when enforcing {topic} environmental safeguards. Legal scholars noted the ruling preserves current compliance deadlines.",
        ),
    ]

    fake_templates = [
        (
            "BOMBSHELL: Secret {topic} Cartel Caught Rigging Prices With Hidden Algorithms!",
            "Unverified social media insiders claim a shadowy syndicate controlling {topic} uses secret military software to double household bills overnight while bribing regulators to bury every complaint. Share this before censors scrub the truth!",
        ),
        (
            "EXPOSED: Leaked {topic} Documents Prove Authorities Are Hiding Massive Cover-Up!",
            "An anonymous blog post alleges explosive classified files prove {topic} officials lied to the public for decades and are preparing emergency lockdowns next week. No verifiable documents were released, yet outrage continues spreading rapidly!",
        ),
        (
            "URGENT ALERT: Doctors Warn {topic} Mandates Contain Secret Chemical Additives!",
            "Viral chain messages claim a mysterious unnamed chemist tested {topic} supplies and discovered banned experimental compounds designed to weaken immune systems. Mainstream fact-checkers are supposedly being paid millions to deny it!",
        ),
        (
            "SHOCKING: Billionaire Donors Quietly Buying Up All {topic} Rights Before Collapse!",
            "Conspiracy podcasts insist global elites formed an overnight pact to seize every {topic} resource and cut off ordinary families by next month. Listeners are urged to stockpile emergency kits immediately before banks close!",
        ),
        (
            "THEY DON'T WANT YOU TO KNOW: One Weird {topic} Trick Defeats All Utility Bills!",
            "Sensational online ads promise a suppressed invention discovered in an abandoned garage cuts {topic} costs to zero instantly. Experts supposedly tried to destroy the blueprints to protect corporate monopolies!",
        ),
        (
            "BREAKING: Whistleblower Claims {topic} Systems Were Hacked by Shadow Operatives!",
            "Rumors circulating across unmoderated forums allege secret foreign agents infiltrated every {topic} database last night without leaving a trace. Authorities have issued no alerts, which commentators claim proves a total cover-up!",
        ),
        (
            "EXCLUSIVE: Secret Underground {topic} Hearings Ordered Complete Media Blackout!",
            "Anonymous influencers claim a hidden tribunal convened at midnight to strip citizens of {topic} protections permanently. Despite zero court records or witness names, viral posts demand immediate panic across social networks!",
        ),
        (
            "MIRACLE BREAKTHROUGH: Forgotten Ancient Method Solves {topic} Crisis Overnight!",
            "Clickbait articles claim a banned century-old manuscript reveals how a single household ingredient eliminates every {topic} problem in minutes, leaving industry scientists completely humiliated and speechless!",
        ),
    ]

    topics = [
        "Healthcare", "Energy Grid", "Water Supply", "Public Transit", "Agriculture",
        "Banking", "Telecommunications", "Aviation", "Higher Education", "Cybersecurity",
        "Pharmaceutical", "Municipal Housing", "Shipping Logistics", "Renewable Power",
    ]

    rows: List[Dict[str, object]] = []
    for title, text in real_records:
        rows.append({"title": title, "text": text, "label": 0})
    for title, text in fake_records:
        rows.append({"title": title, "text": text, "label": 1})

    for topic in topics:
        for t_tpl, b_tpl in real_templates:
            rows.append(
                {
                    "title": t_tpl.format(topic=topic),
                    "text": b_tpl.format(topic=topic),
                    "label": 0,
                }
            )
        for t_tpl, b_tpl in fake_templates:
            rows.append(
                {
                    "title": t_tpl.format(topic=topic),
                    "text": b_tpl.format(topic=topic),
                    "label": 1,
                }
            )

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def load_dataset(csv_path: str | None = None) -> Tuple[pd.DataFrame, str]:
    """Load a labeled CSV dataset if available, otherwise generate the built-in fallback."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {csv_path}")
        df = pd.read_csv(path)
        return _standardize_dataframe(df), str(path)

    candidate_single_files = [
        DATA_DIR / "news.csv",
        BASE_DIR / "news.csv",
        DATA_DIR / "fake_or_real_news.csv",
        BASE_DIR / "fake_or_real_news.csv",
    ]
    for path in candidate_single_files:
        if path.exists():
            df = pd.read_csv(path)
            return _standardize_dataframe(df), str(path)

    # Support Kaggle ISOT Fake.csv + True.csv pair if dropped into data/ or root
    for folder in (DATA_DIR, BASE_DIR):
        fake_csv = folder / "Fake.csv"
        true_csv = folder / "True.csv"
        if fake_csv.exists() and true_csv.exists():
            df_fake = pd.read_csv(fake_csv)
            df_fake["label"] = 1
            df_true = pd.read_csv(true_csv)
            df_true["label"] = 0
            combined = pd.concat([df_fake, df_true], ignore_index=True)
            return _standardize_dataframe(combined), f"{fake_csv.name} + {true_csv.name}"

    # Fallback: clean built-in sample dataset saved for transparency
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = DATA_DIR / "sample_news.csv"
    df = _build_sample_dataset()
    df.to_csv(sample_path, index=False)
    return df, f"Built-in sample fallback ({sample_path.name})"


def _standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and labels into ['title', 'text', 'label']."""
    col_map = {c.lower().strip(): c for c in df.columns}
    title_col = next((col_map[k] for k in ("title", "headline", "subject") if k in col_map), None)
    text_col = next((col_map[k] for k in ("text", "body", "content", "article") if k in col_map), None)
    label_col = next((col_map[k] for k in ("label", "target", "class", "is_fake") if k in col_map), None)

    if text_col is None and title_col is None:
        raise ValueError("Dataset must contain at least a 'title' or 'text' column.")
    if label_col is None:
        raise ValueError("Dataset must contain a 'label' column.")

    standardized = pd.DataFrame(
        {
            "title": df[title_col].fillna("").astype(str) if title_col else "",
            "text": df[text_col].fillna("").astype(str) if text_col else "",
            "label": df[label_col].apply(_normalize_label),
        }
    )
    standardized = standardized[
        (standardized["title"].str.strip() != "") | (standardized["text"].str.strip() != "")
    ].reset_index(drop=True)
    return standardized


def train_and_evaluate(
    csv_path: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    max_rows: int | None = None,
) -> Dict[str, object]:
    """Run preprocessing, train 4 feature/model pipelines, compare metrics, and save the best."""
    df, source_desc = load_dataset(csv_path)
    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        try:
            df, _ = train_test_split(
                df,
                train_size=max_rows,
                stratify=df["label"],
                random_state=42,
            )
            df = df.reset_index(drop=True)
        except ValueError:
            df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        print(f"Loaded dataset: {source_desc} (capped to {len(df)} rows via --max-rows)")
    else:
        print(f"Loaded dataset: {source_desc} ({len(df)} articles)")
    print(f"Class balance: Real={(df['label'] == 0).sum()}, Fake={(df['label'] == 1).sum()}")

    combined_raw = (df["title"].fillna("") + " " + df["text"].fillna("")).tolist()
    cleaned_docs = [preprocess_text(doc) for doc in combined_raw]
    labels = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_docs,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    print(f"Train/Test split (80/20 stratified): {len(X_train)} train / {len(X_test)} test\n")

    rf_cal_method = "isotonic" if len(X_train) >= 1000 else "sigmoid"

    # Define the 2 feature extractors x 2 classifiers = 4 pipelines
    candidates: List[Tuple[str, Pipeline]] = [
        (
            "TF-IDF (Unigrams+Bigrams) + Logistic Regression",
            Pipeline(
                [
                    ("features", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
                    ("clf", LogisticRegression(C=2.5, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "TF-IDF (Unigrams+Bigrams) + Random Forest",
            Pipeline(
                [
                    ("features", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                            method=rf_cal_method,
                            cv=3,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Word Embeddings (Avg Vectors) + Logistic Regression",
            Pipeline(
                [
                    ("features", WordEmbeddingVectorizer(vector_size=100, window=5, min_count=1, random_state=42)),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=2.5, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "Word Embeddings (Avg Vectors) + Random Forest",
            Pipeline(
                [
                    ("features", WordEmbeddingVectorizer(vector_size=100, window=5, min_count=1, random_state=42)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                            method=rf_cal_method,
                            cv=3,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results: List[Dict[str, object]] = []
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_score = (-1.0, -1.0)  # (f1, accuracy)

    header = f"{'Pipeline Combination':<52} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}"
    print(header)
    print("-" * len(header))

    for name, pipeline in candidates:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))

        results.append(
            {
                "name": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
        print(f"{name:<52} {acc:>8.4f} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f}")

        if (f1, acc) > best_score:
            best_score = (f1, acc)
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    embedding_backend = getattr(candidates[2][1].named_steps["features"], "backend_", "Dense Word Vectors")
    print(f"\nWord Embeddings backend used: {embedding_backend}")
    print(f"Best model selected: {best_name} (F1={best_score[0]:.4f}, Accuracy={best_score[1]:.4f})")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_pipeline,
        "model_used": best_name,
        "label_map": LABEL_MAP,
        "metrics": next(r for r in results if r["name"] == best_name),
        "all_results": results,
    }
    joblib.dump(artifact, model_path)
    print(f"Saved best model artifact to: {model_path}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare Fake News Detection NLP pipelines.")
    parser.add_argument("--data", type=str, default=None, help="Optional path to a labeled news CSV file.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional maximum number of dataset rows to use (stratified) for faster test runs.",
    )
    args = parser.parse_args()
    train_and_evaluate(csv_path=args.data, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
