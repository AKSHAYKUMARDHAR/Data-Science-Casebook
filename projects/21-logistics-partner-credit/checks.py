"""Checks that don't need the loan file: examples worked out by hand and made-up data. See PRD.md."""
import numpy as np
import pandas as pd

import core


def _frame(**columns):
    base = {"GrossApproval": [100000.0], "SBAGuaranteedApproval": [75000.0], "InitialInterestRate": [6.0],
            "JobsSupported": [4], "FixedorVariableInterestInd": ["V"], "ProcessingMethod": ["7AG"],
            "RevolverStatus": [0], "BusinessType": ["CORPORATION"], "BusinessAge": [""], "FranchiseCode": [""],
            "NaicsCode": [484121], "ProjectState": ["TX"], "CollateralInd": ["Y"]}
    base.update(columns)
    return pd.DataFrame(base)


def examples():
    """Each example's answer was worked out by hand."""
    d = core.parse_dates
    one = _frame()
    later = one.assign(TermInMonths=[37], LocationID=[1], BankName=["X"], FirstDisbursementDate=["2020-01-01"],
                       SoldSecMrktInd=["Y"], LoanStatus=["CHGOFF"], PaidInFullDate=["2019-01-01"],
                       ChargeOffDate=["2014-01-01"], GrossChargeOffAmount=[5], ProjectCounty=["A"],
                       CongressionalDistrict=[3], SBADistrictOffice=["B"])
    rates = core.interest_rate_scores([5.0, 5.0, 7.0, np.nan], fill=6.0)
    same_rates = core.interest_rate_scores([5.0, 5.0, 5.0], fill=5.0)
    cases = {
        "charged off exactly 48 months after approval counts":
            core.charged_off_in_window(d(["2012-01-31"]), d(["2016-01-31"]))[0] == 1,
        "charged off one day after 48 months doesn't count":
            core.charged_off_in_window(d(["2012-01-31"]), d(["2016-02-01"]))[0] == 0,
        "no charge-off date doesn't count": core.charged_off_in_window(d(["2012-01-31"]), d([None]))[0] == 0,
        "48 months from 31 August ends on 31 August four years later":
            core.charged_off_in_window(d(["2011-08-31", "2011-08-31"]), d(["2015-08-31", "2015-09-01"])).tolist() == [1, 0],
        "NAICS 48 and 49 are kept, others and missing aren't":
            core.in_population([2012] * 7, [484121, "492110", 481111.0, "4841", 531110, None, "4a"], ["PIF"] * 7).tolist()
            == [True, True, True, True, False, False, False],
        "cancelled and undisbursed loans are left out, the rest kept":
            core.in_population([2012] * 5, [484121] * 5, ["CANCLD", "COMMIT", "EXEMPT", "PIF", " chgoff "]).tolist()
            == [False, False, True, True, True],
        "only FY2010-FY2015 are kept": core.in_population([2009, 2010, 2015, 2016], [484121] * 4, ["PIF"] * 4).tolist()
            == [False, True, True, False],
        "years go to the right part": core.part_of([2009, 2010, 2012, 2013, 2014, 2015, 2016]).tolist()
            == ["", "train", "train", "choose", "test", "test", ""],
        "fields recorded after approval, the term and lender fields don't change the inputs":
            core.build_inputs(one).equals(core.build_inputs(later)),
        "the inputs are exactly the planned ones": list(core.build_inputs(one).columns) == core.NUMERIC + core.CATEGORICAL,
        "the scorecard uses only planned inputs": set(core.SCORECARD) <= set(core.NUMERIC + core.CATEGORICAL),
        "no left-out field is read as an input": not set(core.NEVER_INPUTS) & set(core.NEEDED) - {"LoanStatus", "ChargeOffDate", "GrossChargeOffAmount"},
        "personal fields are never read": not set(core.PERSONAL) & set(core.NEEDED),
        "guaranteed share and log amount": abs(core.build_inputs(one).guaranteed_share[0] - 0.75) < 1e-12
            and abs(core.build_inputs(one).log_amount[0] - np.log(100000)) < 1e-12,
        "franchise is Y only with a real code":
            core.build_inputs(pd.concat([_frame(FranchiseCode=[c]) for c in ["", "0", None, "S1234"]],
                                        ignore_index=True)).franchise.tolist()
            == ["N", "N", "N", "Y"],
        "blank categories become MISSING": core.build_inputs(one).business_age[0] == "MISSING",
        "NAICS gives a four-digit group": core.build_inputs(_frame(NaicsCode=[484121.0])).naics4[0] == "4841",
        "an input missing for 60% is dropped, 50% is kept": core.kept_inputs({"a": 0.6, "b": 0.5, "c": 0.0}) == ["b", "c"],
        "B1 ranks higher rates as riskier and fills missing rates": rates[2] > rates[0] and rates[2] > rates[3] > rates[0],
        "B1 breaks ties, the same way every time": len(set(same_rates)) == 3
            and np.array_equal(same_rates, core.interest_rate_scores([5.0, 5.0, 5.0], fill=5.0)),
        "the highest AUC wins": core.choose_option([(1, 0.6), (2, 0.7), (3, 0.65)]) == 2,
        "ties go to the simpler option": core.choose_option([(1, 0.7), (2, 0.7), (3, 0.6)]) == 1,
        "the ends of a range are flagged": [core.inside_range(o, core.TREE_OPTIONS) for o in (50, 100, 800, 1600)]
            == [False, True, True, False],
        "declining 40% of five loans catches 1 of 2": core.caught_share([1, 0, 1, 0, 0], [5, 4, 3, 2, 1], 0.4) == 0.5,
        "declining 34% of three loans rounds up to two": core.caught_share([0, 0, 1], [3, 2, 1], 0.34) == 0.0
            and core.caught_share([0, 1, 1], [3, 2, 1], 0.34) == 0.5,
        "dollars caught": core.dollars_caught([1, 0, 1], [3, 2, 1], [10, 50, 30], 0.34) == 0.25,
        "enough data": [core.enough_to_test(*a) for a in ((999, 150), (1000, 100), (5000, 99))] == [False, True, False],
        "test 1": [core.test_1(*a) for a in ((0.03, 0.001), (0.029, 0.01), (0.05, -0.001), (0.05, 0.0))]
            == [True, False, False, False],
        "test 2": [core.test_2(*a) for a in ((0.05, 0.001), (0.049, 0.01), (0.08, 0.0))] == [True, False, False],
        "test 3": [core.test_3(r) for r in (0.75, 1.25, 0.749, 1.251, 1.0)] == [True, True, False, False, True],
        "an interval of a constant is that constant": core.interval(lambda rows: 0.2, 50)[0] == [0.2, 0.2],
        "invalid resamples are drawn again": core.interval(lambda rows: 1.0, 3, valid=lambda rows: rows.sum() > 0)[1] > 0,
        "tenths cover every loan": sum(r["loans"] for r in core.by_tenth(np.zeros(95), np.linspace(0, 1, 95))) == 95,
    }
    return [{"example": name, "matches": bool(ok)} for name, ok in cases.items()]


def made_up(rng_seed=core.SEED):
    """The model should find a planted pattern, and not find one in shuffled labels."""
    rng = np.random.default_rng(rng_seed)
    n = 6000
    df = _frame()
    df = df.loc[df.index.repeat(n)].reset_index(drop=True)
    df["InitialInterestRate"] = rng.uniform(4, 10, n)
    df["BusinessType"] = rng.choice(["CORPORATION", "INDIVIDUAL", "PARTNERSHIP"], n)
    df["GrossApproval"] = rng.uniform(2e4, 2e6, n)
    risk = -7 + 0.8 * df.InitialInterestRate + 1.5 * (df.BusinessType == "INDIVIDUAL")
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-risk))).astype(int)
    x = core.build_inputs(df)
    categories = {c: sorted(x[c].unique()) for c in core.CATEGORICAL}
    fit, held = np.arange(n) < 4000, np.arange(n) >= 4000
    model = core.make_lightgbm(200).fit(core.lightgbm_frame(x[fit], categories), y[fit])
    planted = core.auc(y[held], model.predict_proba(core.lightgbm_frame(x[held], categories))[:, 1])
    shuffled = rng.permutation(y)
    model = core.make_lightgbm(200).fit(core.lightgbm_frame(x[fit], categories), shuffled[fit])
    noise = core.auc(shuffled[held], model.predict_proba(core.lightgbm_frame(x[held], categories))[:, 1])
    return {"planted_pattern_auc": planted, "shuffled_labels_auc": noise,
            "passed": planted >= 0.75 and 0.45 <= noise <= 0.55}
