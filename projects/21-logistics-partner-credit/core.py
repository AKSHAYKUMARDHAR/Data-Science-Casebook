"""Rules for project 21, written to match PRD.md. Nothing here reads files or downloads anything."""
import math

import numpy as np
import pandas as pd

SEED = 42
FIRST_FY, LAST_FY = 2010, 2015
PARTS = {"train": (2010, 2011, 2012), "choose": (2013,), "test": (2014, 2015)}
WINDOW_MONTHS = 48
LEFT_OUT_STATUS = ("CANCLD", "COMMIT")
NAICS_PREFIXES = ("48", "49")

# The SBA data dictionary's 7(a) fields (checked against the file's header, ignoring case and spaces).
DICTIONARY_7A = [
    "AsOfDate", "Program", "LocationID", "BorrName", "BorrStreet", "BorrCity", "BorrState", "BorrZip", "BankName",
    "BankFDICNumber", "BankNCUANumber", "BankStreet", "BankCity", "BankState", "BankZip", "GrossApproval",
    "SBAGuaranteedApproval", "ApprovalDate", "ApprovalFY", "FirstDisbursementDate", "ProcessingMethod",
    "InitialInterestRate", "FixedorVariableInterestInd", "TermInMonths", "NaicsCode", "NaicsDescription",
    "FranchiseCode", "FranchiseName", "ProjectCounty", "ProjectState", "SBADistrictOffice", "CongressionalDistrict",
    "BusinessType", "BusinessAge", "LoanStatus", "PaidInFullDate", "ChargeOffDate", "GrossChargeOffAmount",
    "RevolverStatus", "JobsSupported", "CollateralInd", "SoldSecMrktInd",
]
# Removed as the file is read, so they're never in memory.
PERSONAL = ("BorrName", "BorrStreet", "BorrCity", "BorrZip")
# The columns that are read. Everything else, apart from PERSONAL, is read for the file checks only.
NEEDED = ["AsOfDate", "Program", "GrossApproval", "SBAGuaranteedApproval", "ApprovalDate", "ApprovalFY",
          "ProcessingMethod", "InitialInterestRate", "FixedorVariableInterestInd", "NaicsCode", "FranchiseCode",
          "ProjectState", "BusinessType", "BusinessAge", "LoanStatus", "ChargeOffDate", "GrossChargeOffAmount",
          "RevolverStatus", "JobsSupported", "CollateralInd"]
# Inputs. Nothing recorded after approval, no loan term, no lender fields.
NUMERIC = ["log_amount", "guaranteed_share", "interest_rate", "jobs_supported"]
CATEGORICAL = ["fixed_or_variable", "processing_method", "revolver", "business_type", "business_age", "franchise",
               "naics4", "state", "collateral"]
SCORECARD = ["log_amount", "guaranteed_share", "business_type", "business_age", "franchise", "revolver",
             "fixed_or_variable", "collateral"]
NEVER_INPUTS = ("TermInMonths", "LocationID", "BankName", "FirstDisbursementDate", "SoldSecMrktInd", "LoanStatus",
                "PaidInFullDate", "ChargeOffDate", "GrossChargeOffAmount", "ProjectCounty", "CongressionalDistrict",
                "SBADistrictOffice")
MISSING_LIMIT = 0.5

C_OPTIONS = [0.001, 0.01, 0.1, 1, 10, 100]
TREE_OPTIONS = [50, 100, 200, 400, 800, 1600]
LIGHTGBM = {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50, "random_state": SEED, "verbose": -1}

MIN_TEST_LOANS, MIN_TEST_BAD, MIN_TRAIN_BAD, MIN_CHOOSE_BAD = 1000, 100, 100, 30
MAX_SINGLE_AUC, MAX_CHOOSE_AUC = 0.80, 0.90
MIN_AUC_GAIN, MIN_CAUGHT_GAIN, DECLINE = 0.03, 0.05, 0.20
CALIBRATION = (0.75, 1.25)
RESAMPLES, EPS = 2000, 1e-12


# ---------------- population, outcome and split ----------------
def naics_text(values):
    """NAICS codes as digit strings ('' if missing), whether they were read as numbers or text."""
    s = pd.Series(values).astype("string").str.strip().fillna("")
    return s.str.replace(r"\.0+$", "", regex=True).where(s.str.fullmatch(r"\d+(\.0+)?"), "")


def status_text(values):
    return pd.Series(values).astype("string").str.strip().str.upper().fillna("")


def in_population(fy, naics, status):
    """True for 7(a) loans to transport and warehousing businesses, approved FY2010-FY2015, not cancelled or undisbursed."""
    fy = pd.to_numeric(pd.Series(fy), errors="coerce")
    return (fy.between(FIRST_FY, LAST_FY) & naics_text(naics).str[:2].isin(NAICS_PREFIXES)
            & ~status_text(status).isin(LEFT_OUT_STATUS)).to_numpy()


def part_of(fy):
    """'train', 'choose', 'test' or '' for each approval year."""
    fy = pd.to_numeric(pd.Series(fy), errors="coerce")
    out = np.full(len(fy), "", dtype=object)
    for name, years in PARTS.items():
        out[fy.isin(years).to_numpy()] = name
    return out


def charged_off_in_window(approval, charge_off):
    """1 if the charge-off date is no more than 48 months after approval, else 0."""
    approval, charge_off = pd.Series(approval), pd.Series(charge_off)
    limit = approval + pd.DateOffset(months=WINDOW_MONTHS)
    return (charge_off.notna() & (charge_off <= limit)).astype(int).to_numpy()


def parse_dates(values):
    return pd.to_datetime(pd.Series(values), errors="coerce", format="mixed")


# ---------------- inputs ----------------
def _category(values):
    s = pd.Series(values).astype("string").str.strip().str.upper().fillna("")
    return s.where((s != "") & (s != "NAN"), "MISSING").astype(str)


def build_inputs(df):
    """Inputs known at approval. Only the columns named here are used, so later fields can't leak in."""
    amount = pd.to_numeric(df["GrossApproval"], errors="coerce")
    franchise = df["FranchiseCode"].astype("string").str.strip().fillna("")
    return pd.DataFrame({
        "log_amount": np.log(amount.where(amount > 0)),
        "guaranteed_share": pd.to_numeric(df["SBAGuaranteedApproval"], errors="coerce") / amount.where(amount > 0),
        "interest_rate": pd.to_numeric(df["InitialInterestRate"], errors="coerce"),
        "jobs_supported": pd.to_numeric(df["JobsSupported"], errors="coerce"),
        "fixed_or_variable": _category(df["FixedorVariableInterestInd"]),
        "processing_method": _category(df["ProcessingMethod"]),
        "revolver": _category(df["RevolverStatus"]),
        "business_type": _category(df["BusinessType"]),
        "business_age": _category(df["BusinessAge"]),
        "franchise": np.where(franchise.isin(["", "0", "00000", "0.0"]), "N", "Y"),
        "naics4": naics_text(df["NaicsCode"]).str[:4].replace("", "MISSING").to_numpy(),
        "state": _category(df["ProjectState"]),
        "collateral": _category(df["CollateralInd"]),
    }, index=df.index)


def missing_shares(x):
    return {c: float(x[c].isna().mean() if c in NUMERIC else (x[c] == "MISSING").mean()) for c in x.columns}


def kept_inputs(shares):
    """Inputs missing for more than half of the training loans are dropped."""
    return [c for c, share in shares.items() if share <= MISSING_LIMIT + EPS]


# ---------------- methods ----------------
def interest_rate_scores(rate, fill, seed=SEED):
    """B1: higher rate, higher risk. Missing rates get the training median. Ties are broken at random."""
    rate = pd.Series(rate, dtype=float).fillna(fill).to_numpy()
    order = np.random.default_rng(seed).permutation(len(rate))
    jitter = np.empty(len(rate))
    jitter[order] = np.arange(len(rate)) / (len(rate) + 1)
    return rate + jitter * 1e-6


def make_scorecard(C, columns):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = [c for c in columns if c in NUMERIC]
    categorical = [c for c in columns if c in CATEGORICAL]
    prepare = ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("groups", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prepare", prepare), ("fit", LogisticRegression(C=C, max_iter=5000))])


def lightgbm_frame(x, categories):
    """Category columns use the training categories, so unseen values become missing."""
    out = x.copy()
    for c, values in categories.items():
        if c in out.columns:
            out[c] = pd.Categorical(out[c], categories=values)
    return out


def make_lightgbm(trees):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=trees, **LIGHTGBM)


def choose_option(results):
    """results: [(option, AUC), ...] from simplest to most complex. Highest AUC wins; ties go to the simpler one."""
    best = results[0]
    for option, auc in results[1:]:
        if auc > best[1] + EPS:
            best = (option, auc)
    return best[0]


def inside_range(option, options):
    return option not in (options[0], options[-1])


# ---------------- scoring ----------------
def auc(y, scores):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, scores))


def caught_share(y, scores, share=DECLINE):
    """Share of charged-off loans among the riskiest `share` of loans (rounded up)."""
    y, scores = np.asarray(y), np.asarray(scores)
    k = math.ceil(share * len(y) - EPS)
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def dollars_caught(y, scores, dollars, share=DECLINE):
    y, scores, dollars = np.asarray(y), np.asarray(scores), np.asarray(dollars, dtype=float)
    k = math.ceil(share * len(y) - EPS)
    top = np.argsort(-scores, kind="stable")[:k]
    bad = dollars * y
    return float(bad[top].sum() / bad.sum()) if bad.sum() > 0 else float("nan")


def enough_to_test(loans, bad):
    return loans >= MIN_TEST_LOANS and bad >= MIN_TEST_BAD


def interval(statistic, n, seed=SEED, reps=RESAMPLES, valid=None):
    """90% interval from resampling rows. Resamples where `valid` is False are drawn again; the number is returned."""
    rng = np.random.default_rng(seed)
    values, redrawn = [], 0
    while len(values) < reps:
        rows = rng.integers(0, n, n)
        if valid is not None and not valid(rows):
            redrawn += 1
            continue
        values.append(statistic(rows))
    low, high = np.quantile(values, [0.05, 0.95])
    return [float(low), float(high)], redrawn


def test_1(gain, low):
    return gain >= MIN_AUC_GAIN - EPS and low > 0


def test_2(gain, low):
    return gain >= MIN_CAUGHT_GAIN - EPS and low > 0


def test_3(ratio):
    return CALIBRATION[0] - EPS <= ratio <= CALIBRATION[1] + EPS


def by_tenth(y, probability):
    """Predicted and actual charge-off rates by tenth of predicted risk."""
    order = np.argsort(probability, kind="stable")
    rows = []
    for n, part in enumerate(np.array_split(order, 10), 1):
        rows.append({"tenth": n, "loans": int(len(part)), "predicted": float(np.mean(probability[part])),
                     "actual": float(np.mean(np.asarray(y)[part]))})
    return rows
