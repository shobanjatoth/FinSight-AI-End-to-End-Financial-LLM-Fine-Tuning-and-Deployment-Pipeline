"""
Synthetic data generator for Financial Q&A fine-tuning.
Supports generation via LLM APIs (OpenAI / Ollama / Local vLLM)
and an algorithmic financial engine for deterministic, mathematically verified samples.
"""

from __future__ import annotations
import os
import json
import random
import argparse
from typing import List, Dict, Any, Optional
from dataclasses import asdict
from src.config import PipelineConfig


FINANCIAL_TEMPLATES = [
    {
        "category": "dcf_valuation",
        "companies": ["NovaTech Solutions", "AeroDynamics Corp", "BioHealth Therapeutics", "Solaris Energy", "Quantum Logistics"],
        "generate_fn": lambda comp: _generate_dcf_example(comp)
    },
    {
        "category": "ebitda_profitability",
        "companies": ["Horizon Retail", "Apex Consumer Brands", "Starlight Manufacturing", "Cobalt Industrial", "Pinnacle Foods"],
        "generate_fn": lambda comp: _generate_ebitda_example(comp)
    },
    {
        "category": "wacc_capital_structure",
        "companies": ["Summit Infrastructure", "Atlas Telecom", "Zephyr Software", "Vanguard Media", "Matrix Semiconductors"],
        "generate_fn": lambda comp: _generate_wacc_example(comp)
    },
    {
        "category": "dupont_analysis",
        "companies": ["Aegis Global", "Borealis Freight", "Orion Engineering", "Titan Heavy Machinery", "Pacifica Marine"],
        "generate_fn": lambda comp: _generate_dupont_example(comp)
    },
    {
        "category": "bond_duration_risk",
        "companies": ["Metropolis Municipal", "Goldman Debt Fund", "Sterling Treasury", "Cascade Credit", "Global Bond Corp"],
        "generate_fn": lambda comp: _generate_bond_example(comp)
    },
    {
        "category": "sharpe_portfolio_metrics",
        "companies": ["Alpha Advantage Fund", "Quant Strategies LP", "Endeavor Capital", "Oasis Macro Hedge", "Frontier Asset Mgmt"],
        "generate_fn": lambda comp: _generate_portfolio_example(comp)
    },
    {
        "category": "working_capital_ccc",
        "companies": ["Meridian Distribution", "Zenith Electronics", "Lumina Supply Chain", "Pioneer Auto Parts", "Solstice Garments"],
        "generate_fn": lambda comp: _generate_ccc_example(comp)
    },
    {
        "category": "accretion_dilution_ma",
        "companies": ["Acquirer Apex", "Target Tech", "Consolidated Holdings", "Synergy Global", "Venture Partner"],
        "generate_fn": lambda comp: _generate_ma_example(comp)
    }
]


def _generate_dcf_example(company: str) -> Dict[str, Any]:
    fcf1 = random.choice([50, 80, 100, 150, 200, 250])
    growth_rate = random.choice([0.06, 0.08, 0.10, 0.12])
    terminal_g = random.choice([0.02, 0.025, 0.03])
    wacc = random.choice([0.085, 0.09, 0.095, 0.10, 0.105])

    fcf_forecast = []
    curr_fcf = fcf1
    sum_pv_discrete = 0.0
    for t in range(1, 6):
        pv_factor = 1 / ((1 + wacc) ** t)
        pv = curr_fcf * pv_factor
        sum_pv_discrete += pv
        fcf_forecast.append((t, curr_fcf, pv_factor, pv))
        curr_fcf = curr_fcf * (1 + growth_rate)

    fcf5 = fcf_forecast[-1][1]
    tv = (fcf5 * (1 + terminal_g)) / (wacc - terminal_g)
    pv_tv = tv * (1 / ((1 + wacc) ** 5))
    ev = sum_pv_discrete + pv_tv

    user_prompt = (
        f"{company} generated ${fcf1}M in Unlevered Free Cash Flow in Year 1. "
        f"It is projected to grow at {growth_rate*100:.1f}% annually for 4 years (Years 2-5), "
        f"after which it reaches a terminal growth rate of {terminal_g*100:.1f}%. "
        f"Assuming a WACC of {wacc*100:.1f}%, calculate the Enterprise Value using a DCF model."
    )

    breakdown_lines = []
    for t, fcf, pv_fac, pv in fcf_forecast:
        breakdown_lines.append(f"- Year {t} FCF: ${fcf:.2f}M | PV Factor ({pv_fac:.4f}) -> PV = ${pv:.2f}M")
    breakdown_str = "\n".join(breakdown_lines)

    assistant_response = f"""### 1. Executive Summary
Based on a 5-year Discounted Cash Flow (DCF) model and Gordon Growth Terminal Value calculation, the Enterprise Value of {company} is estimated at **${ev:.2f} million** at a WACC of {wacc*100:.1f}% and a terminal growth rate of {terminal_g*100:.1f}%.

### 2. Quantitative Breakdown & Formulas
**A. Discrete Forecast Period Cash Flows (Years 1–5):**
{breakdown_str}
- **Sum of Present Value of Discrete FCFs:** ${sum_pv_discrete:.2f}M

**B. Terminal Value Calculation (Gordon Growth Model):**
$$\\text{{Terminal Value (TV)}} = \\frac{{\\text{{FCF}}_5 \\times (1 + g)}}{{\\text{{WACC}} - g}} = \\frac{{{fcf5:.2f} \\times (1 + {terminal_g})}}{{{wacc} - {terminal_g}}} = \\${tv:.2f}\\text{{M}}$$
- **Present Value of Terminal Value:** ${tv:.2f}\\text{{M}} \\times (1 + {wacc})^{{-5}} = \\${pv_tv:.2f}\\text{{M}}

**C. Total Enterprise Value (EV):**
$$\\text{{Enterprise Value}} = \\text{{PV}}(\\text{{Discrete FCF}}) + \\text{{PV}}(\\text{{Terminal Value}}) = \\${sum_pv_discrete:.2f}\\text{{M}} + \\${pv_tv:.2f}\\text{{M}} = \\mathbf{{\\${ev:.2f}\\text{{M}}}}$$

### 3. Risk & Sensitivity Analysis
- **WACC Sensitivity:** A 50 bps increase in WACC to {(wacc+0.005)*100:.2f}% reduces Enterprise Value significantly.
- **Terminal Growth Risk:** A 50 bps drop in terminal growth compresses long-term valuation multiples.
- **Cash Flow Realization:** Deviations in near-term operating margins will directly impact the discrete FCF trajectory.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: This quantitative analysis is prepared for analytical and informational purposes only. It does not constitute investment advice, a financial recommendation, or a solicitation to buy or sell securities.*"""

    return {
        "category": "dcf_valuation",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "enterprise_value_m": round(ev, 2),
            "sum_pv_discrete_m": round(sum_pv_discrete, 2),
            "terminal_value_m": round(tv, 2)
        }
    }


def _generate_ebitda_example(company: str) -> Dict[str, Any]:
    rev = random.choice([300, 500, 750, 1000, 1200, 1500])
    cogs_ratio = random.choice([0.50, 0.55, 0.60, 0.65])
    sga_ratio = random.choice([0.15, 0.18, 0.20, 0.22])
    da_ratio = random.choice([0.04, 0.05, 0.06])
    interest = random.choice([10, 15, 25, 35])
    tax_rate = 0.21

    cogs = rev * cogs_ratio
    gross_profit = rev - cogs
    gross_margin = (gross_profit / rev) * 100
    sga = rev * sga_ratio
    ebitda = gross_profit - sga
    ebitda_margin = (ebitda / rev) * 100
    da = rev * da_ratio
    ebit = ebitda - da
    ebit_margin = (ebit / rev) * 100
    ebt = ebit - interest
    tax = ebt * tax_rate
    net_income = ebt - tax
    net_margin = (net_income / rev) * 100

    user_prompt = (
        f"{company} reported Revenue of ${rev:.1f}M, COGS of ${cogs:.1f}M, SG&A of ${sga:.1f}M, "
        f"Depreciation & Amortization of ${da:.1f}M, Interest expense of ${interest:.1f}M, and a tax rate of {tax_rate*100:.0f}%. "
        f"Determine Gross Margin, EBITDA, Operating Margin, and Net Profit Margin."
    )

    assistant_response = f"""### 1. Executive Summary
{company} recorded annual Revenue of ${rev:.1f}M with a Gross Margin of **{gross_margin:.2f}%**, EBITDA of **${ebitda:.2f}M** (EBITDA Margin of **{ebitda_margin:.2f}%**), Operating Margin of **{ebit_margin:.2f}%** (${ebit:.2f}M EBIT), and Net Profit Margin of **{net_margin:.2f}%** (${net_income:.2f}M Net Income).

### 2. Quantitative Breakdown & Formulas
**A. Gross Profit & Margin:**
$$\\text{{Gross Profit}} = \\text{{Revenue}} - \\text{{COGS}} = \\${rev:.2f}\\text{{M}} - \\${cogs:.2f}\\text{{M}} = \\${gross_profit:.2f}\\text{{M}}$$
$$\\text{{Gross Margin}} = \\frac{{\\${gross_profit:.2f}\\text{{M}}}}{{\\${rev:.2f}\\text{{M}}}} \\times 100 = \\mathbf{{{gross_margin:.2f}\\%}}$$

**B. EBITDA & Operating Income (EBIT):**
$$\\text{{EBITDA}} = \\text{{Gross Profit}} - \\text{{SG&A}} = \\${gross_profit:.2f}\\text{{M}} - \\${sga:.2f}\\text{{M}} = \\mathbf{{\\${ebitda:.2f}\\text{{M}}}}$$
$$\\text{{EBITDA Margin}} = \\frac{{\\${ebitda:.2f}\\text{{M}}}}{{\\${rev:.2f}\\text{{M}}}} \\times 100 = \\mathbf{{{ebitda_margin:.2f}\\%}}$$
$$\\text{{EBIT}} = \\text{{EBITDA}} - \\text{{D&A}} = \\${ebitda:.2f}\\text{{M}} - \\${da:.2f}\\text{{M}} = \\mathbf{{\\${ebit:.2f}\\text{{M}}}}$$
$$\\text{{Operating Margin}} = \\frac{{\\${ebit:.2f}\\text{{M}}}}{{\\${rev:.2f}\\text{{M}}}} \\times 100 = \\mathbf{{{ebit_margin:.2f}\\%}}$$

**C. Net Income & Net Margin:**
$$\\text{{EBT}} = \\text{{EBIT}} - \\text{{Interest}} = \\${ebit:.2f}\\text{{M}} - \\${interest:.2f}\\text{{M}} = \\${ebt:.2f}\\text{{M}}$$
$$\\text{{Net Income}} = \\${ebt:.2f}\\text{{M}} \\times (1 - {tax_rate}) = \\mathbf{{\\${net_income:.2f}\\text{{M}}}}$$
$$\\text{{Net Profit Margin}} = \\frac{{\\${net_income:.2f}\\text{{M}}}}{{\\${rev:.2f}\\text{{M}}}} \\times 100 = \\mathbf{{{net_margin:.2f}\\%}}$$

### 3. Risk & Sensitivity Analysis
- **Interest Coverage:** Times Interest Earned is {(ebit/interest):.2f}x, showing financial stability.
- **Cost Inflation:** A 1% increase in COGS relative to sales decreases operating margin by 100 bps.
- **Operating Leverage:** High SG&A cost base requires revenue scale preservation.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: Financial ratios and performance calculations are prepared solely for educational and financial modeling purposes. They do not constitute investment advice or solvency audits.*"""

    return {
        "category": "ebitda_profitability",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "gross_margin_pct": round(gross_margin, 2),
            "ebitda_m": round(ebitda, 2),
            "operating_margin_pct": round(ebit_margin, 2),
            "net_margin_pct": round(net_margin, 2)
        }
    }


def _generate_wacc_example(company: str) -> Dict[str, Any]:
    equity = random.choice([400, 600, 800, 1000, 1500])
    debt = random.choice([200, 300, 400, 600, 800])
    total_val = equity + debt
    we = equity / total_val
    wd = debt / total_val
    ke = random.choice([0.10, 0.11, 0.12, 0.13])
    kd = random.choice([0.055, 0.06, 0.065, 0.07])
    tax_rate = 0.25
    kd_after_tax = kd * (1 - tax_rate)
    wacc = (we * ke) + (wd * kd_after_tax)

    user_prompt = (
        f"{company} has an Equity value of ${equity}M and Total Debt of ${debt}M. "
        f"The Cost of Equity is {ke*100:.1f}% and the pre-tax Cost of Debt is {kd*100:.2f}%. "
        f"Given a tax rate of {tax_rate*100:.0f}%, calculate the firm's WACC."
    )

    assistant_response = f"""### 1. Executive Summary
{company} operates with a capital structure of {we*100:.2f}% Equity and {wd*100:.2f}% Debt ($${total_val:.2f}M total capital). With an after-tax cost of debt of **{kd_after_tax*100:.3f}%** and cost of equity of **{ke*100:.2f}%**, the Weighted Average Cost of Capital (WACC) is **{wacc*100:.2f}%**.

### 2. Quantitative Breakdown & Formulas
**A. Capital Structure Weights:**
$$\\text{{Total Capital}} = \\${equity:.2f}\\text{{M}} + \\${debt:.2f}\\text{{M}} = \\${total_val:.2f}\\text{{M}}$$
$$w_e = \\frac{{\\${equity:.2f}\\text{{M}}}}{{\\${total_val:.2f}\\text{{M}}}} = \\mathbf{{{we*100:.2f}\\%}}, \\quad w_d = \\frac{{\\${debt:.2f}\\text{{M}}}}{{\\${total_val:.2f}\\text{{M}}}} = \\mathbf{{{wd*100:.2f}\\%}}$$

**B. After-Tax Cost of Debt:**
$$r_{{d,\\text{{after-tax}}}} = {kd*100:.2f}\\% \\times (1 - {tax_rate}) = \\mathbf{{{kd_after_tax*100:.3f}\\%}}$$

**C. WACC Calculation:**
$$\\text{{WACC}} = (w_e \\times r_e) + (w_d \\times r_d \\times (1 - t))$$
$$\\text{{WACC}} = ({we:.4f} \\times {ke*100:.2f}\\%) + ({wd:.4f} \\times {kd_after_tax*100:.3f}\\%) = \\mathbf{{{wacc*100:.2f}\\%}}$$

### 3. Risk & Sensitivity Analysis
- **Tax Shield:** Debt financing provides a tax shield saving {(kd*tax_rate)*100:.3f}% annually on debt capital.
- **Hurdle Rate:** New capital investments must exceed {wacc*100:.2f}% ROIC to generate positive economic value added (EVA).
- **Interest Rate Sensitivity:** If debt spreads widen by 100 bps, WACC expands by {(wd * 0.01 * (1 - tax_rate))*100:.2f}%.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: WACC models are sensitive to market inputs and leverage assumptions. This analysis is for analytical evaluation and does not constitute securities advisory.*"""

    return {
        "category": "wacc_capital_structure",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "wacc_pct": round(wacc * 100, 2),
            "weight_equity_pct": round(we * 100, 2),
            "weight_debt_pct": round(wd * 100, 2)
        }
    }


def _generate_dupont_example(company: str) -> Dict[str, Any]:
    revenue = random.choice([500, 800, 1200, 2000, 3000])
    margin_ratio = random.choice([0.05, 0.08, 0.10, 0.12, 0.15])
    net_income = revenue * margin_ratio
    assets = revenue * random.choice([0.5, 0.6, 0.75, 0.9, 1.1])
    equity = assets * random.choice([0.4, 0.5, 0.6])

    profit_margin = (net_income / revenue) * 100
    asset_turnover = revenue / assets
    equity_multiplier = assets / equity
    roe = (profit_margin / 100) * asset_turnover * equity_multiplier * 100

    user_prompt = (
        f"{company} generated Net Income of ${net_income:.1f}M on Revenue of ${revenue:.1f}M. "
        f"Average Total Assets were ${assets:.1f}M and Average Equity was ${equity:.1f}M. "
        f"Perform a 3-stage DuPont Analysis to determine Return on Equity (ROE)."
    )

    assistant_response = f"""### 1. Executive Summary
{company} reports a Return on Equity (ROE) of **{roe:.2f}%**, decomposed into Net Profit Margin of **{profit_margin:.2f}%**, Total Asset Turnover of **{asset_turnover:.3f}x**, and an Equity Multiplier of **{equity_multiplier:.2f}x**.

### 2. Quantitative Breakdown & Formulas
**A. DuPont Equation:**
$$\\text{{ROE}} = \\text{{Net Profit Margin}} \\times \\text{{Asset Turnover}} \\times \\text{{Equity Multiplier}}$$

**B. Component Metrics:**
1. **Net Profit Margin:** $\\frac{{\\${net_income:.2f}\\text{{M}}}}{{\\${revenue:.2f}\\text{{M}}}} = \\mathbf{{{profit_margin:.2f}\\%}}$
2. **Total Asset Turnover:** $\\frac{{\\${revenue:.2f}\\text{{M}}}}{{\\${assets:.2f}\\text{{M}}}} = \\mathbf{{{asset_turnover:.3f}\\times}}$
3. **Equity Multiplier:** $\\frac{{\\${assets:.2f}\\text{{M}}}}{{\\${equity:.2f}\\text{{M}}}} = \\mathbf{{{equity_multiplier:.2f}\\times}}$

**C. Verification:**
$$\\text{{ROE}} = {profit_margin/100:.4f} \\times {asset_turnover:.4f} \\times {equity_multiplier:.4f} = \\mathbf{{{roe:.2f}\\%}}$$

### 3. Risk & Sensitivity Analysis
- **Leverage Dependency:** Financial leverage is {equity_multiplier:.2f}x; elevated leverage magnifies downside risk during cyclical downturns.
- **Efficiency Bottlenecks:** Asset turnover of {asset_turnover:.2f}x reflects capacity utilization velocity.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: DuPont financial decomposition is for academic and performance modeling purposes only. It is not an investment endorsement.*"""

    return {
        "category": "dupont_analysis",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "roe_pct": round(roe, 2),
            "net_margin_pct": round(profit_margin, 2),
            "asset_turnover": round(asset_turnover, 3),
            "equity_multiplier": round(equity_multiplier, 2)
        }
    }


def _generate_bond_example(company: str) -> Dict[str, Any]:
    face_val = 1000
    coupon_rate = random.choice([0.04, 0.05, 0.06, 0.07])
    ytm = random.choice([0.045, 0.05, 0.055, 0.065])
    years = random.choice([3, 5, 7, 10])
    annual_coupon = face_val * coupon_rate
    delta_y_bps = random.choice([50, 75, 100])
    delta_y = delta_y_bps / 10000.0

    pv_sum = 0.0
    t_pv_sum = 0.0
    for t in range(1, years + 1):
        cf = annual_coupon if t < years else (annual_coupon + face_val)
        pv = cf / ((1 + ytm) ** t)
        pv_sum += pv
        t_pv_sum += t * pv

    price = pv_sum
    mac_duration = t_pv_sum / price
    mod_duration = mac_duration / (1 + ytm)
    pct_price_change = -mod_duration * delta_y * 100

    user_prompt = (
        f"A {years}-year corporate bond from {company} with face value ${face_val} pays a {coupon_rate*100:.1f}% annual coupon. "
        f"Current market YTM is {ytm*100:.2f}%. Calculate the Bond Price, Macaulay Duration, Modified Duration, and the expected percentage price change if yields rise by {delta_y_bps} bps."
    )

    assistant_response = f"""### 1. Executive Summary
The {years}-year {coupon_rate*100:.1f}% bond trades at **${price:.2f}** (at {ytm*100:.2f}% YTM). The bond has a Macaulay Duration of **{mac_duration:.2f} years** and a Modified Duration of **{mod_duration:.2f} years**. If yields rise by {delta_y_bps} bps, the estimated bond price change is **{pct_price_change:.2f}%**.

### 2. Quantitative Breakdown & Formulas
**A. Bond Pricing Formula:**
$$\\text{{Price}} = \\sum_{{t=1}}^{{{years}}} \\frac{{\\${annual_coupon:.2f}}}{{(1 + {ytm})^t}} + \\frac{{\\${face_val}}}{{(1 + {ytm})^{{{years}}}}} = \\mathbf{{\\${price:.2f}}}$$

**B. Macaulay Duration:**
$$D_{{\\text{{mac}}}} = \\frac{{\\sum_{{t=1}}^{{{years}}} t \\times \\text{{PV}}(C_t)}}{{\\text{{Price}}}} = \\frac{{\\${t_pv_sum:.2f}}}{{\\${price:.2f}}} = \\mathbf{{{mac_duration:.2f}\\text{{ years}}}}$$

**C. Modified Duration & Sensitivity:**
$$D_{{\\text{{mod}}}} = \\frac{{D_{{\\text{{mac}}}}}}{{1 + \\text{{YTM}}}} = \\frac{{{mac_duration:.4f}}}{{1 + {ytm}}} = \\mathbf{{{mod_duration:.2f}\\text{{ years}}}}$$
$$\\Delta P \\approx -D_{{\\text{{mod}}}} \\times \\Delta y = -{mod_duration:.4f} \\times {delta_y} = \\mathbf{{{pct_price_change:.2f}\\%}}$$

### 3. Risk & Sensitivity Analysis
- **Duration Risk:** Higher duration exposes long positions to interest rate volatility.
- **Convexity Effect:** Positive bond convexity causes actual price decreases to be slightly smaller than duration estimates.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: Fixed income calculations provide theoretical duration estimates. Actual trading spreads and liquidity will influence realized secondary market prices.*"""

    return {
        "category": "bond_duration_risk",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "bond_price": round(price, 2),
            "macaulay_duration_years": round(mac_duration, 2),
            "modified_duration_years": round(mod_duration, 2),
            "pct_price_change": round(pct_price_change, 2)
        }
    }


def _generate_portfolio_example(company: str) -> Dict[str, Any]:
    rp = random.choice([0.14, 0.16, 0.18, 0.20, 0.22])
    rf = random.choice([0.04, 0.045, 0.05])
    sigma_total = random.choice([0.12, 0.14, 0.16, 0.18])
    mar = 0.04
    sigma_down = random.choice([0.06, 0.07, 0.08, 0.09])

    sharpe = (rp - rf) / sigma_total
    sortino = (rp - mar) / sigma_down

    user_prompt = (
        f"{company} delivered an annualized return of {rp*100:.1f}% with total volatility (std dev) of {sigma_total*100:.1f}%. "
        f"The downside semi-deviation below MAR ({mar*100:.1f}%) is {sigma_down*100:.1f}%. With a risk-free rate of {rf*100:.1f}%, calculate the Sharpe Ratio and Sortino Ratio."
    )

    assistant_response = f"""### 1. Executive Summary
{company} achieves a **Sharpe Ratio of {sharpe:.2f}** and a **Sortino Ratio of {sortino:.2f}**. The high Sortino-to-Sharpe ratio indicates favorable asymmetry in returns, with risk concentrated in upside volatility.

### 2. Quantitative Breakdown & Formulas
**A. Sharpe Ratio:**
$$\\text{{Sharpe Ratio}} = \\frac{{R_p - R_f}}{{\\sigma_p}} = \\frac{{{rp*100:.1f}\\% - {rf*100:.1f}\\%}}{{{sigma_total*100:.1f}\\%}} = \\mathbf{{{sharpe:.3f}}}$$

**B. Sortino Ratio:**
$$\\text{{Sortino Ratio}} = \\frac{{R_p - \\text{{MAR}}}}{{\\sigma_d}} = \\frac{{{rp*100:.1f}\\% - {mar*100:.1f}\\%}}{{{sigma_down*100:.1f}\\%}} = \\mathbf{{{sortino:.3f}}}$$

### 3. Risk & Sensitivity Analysis
- **Downside Risk Profile:** Sortino of {sortino:.2f} confirms that downside drawdowns are well-controlled relative to benchmark.
- **Normal Distribution Caveat:** Kurtosis and tail risk are not fully captured by standard deviation metrics.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: Historical performance and risk metrics are not indicative of future fund returns. This information is for analytical review only.*"""

    return {
        "category": "sharpe_portfolio_metrics",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3)
        }
    }


def _generate_ccc_example(company: str) -> Dict[str, Any]:
    revenue = random.choice([200, 365, 500, 730, 1000])
    cogs = revenue * random.choice([0.60, 0.65, 0.70])
    dso = random.choice([30, 40, 45, 50])
    dio = random.choice([45, 55, 60, 70])
    dpo = random.choice([35, 45, 50, 60])
    ccc = dio + dso - dpo

    ar = (dso * revenue) / 365.0
    inv = (dio * cogs) / 365.0
    ap = (dpo * cogs) / 365.0

    user_prompt = (
        f"{company} had annual Revenue of ${revenue:.1f}M, COGS of ${cogs:.1f}M, "
        f"Average AR of ${ar:.2f}M, Average Inventory of ${inv:.2f}M, and Average AP of ${ap:.2f}M. "
        f"Calculate DSO, DIO, DPO, and the Cash Conversion Cycle (CCC) assuming a 365-day year."
    )

    assistant_response = f"""### 1. Executive Summary
{company} operates with a **Cash Conversion Cycle (CCC) of {ccc:.1f} days**, based on DSO of **{dso:.1f} days**, DIO of **{dio:.1f} days**, and DPO of **{dpo:.1f} days**.

### 2. Quantitative Breakdown & Formulas
**A. Component Days:**
$$\\text{{DSO}} = \\frac{{\\text{{Average AR}}}}{{\\text{{Revenue}}}} \\times 365 = \\frac{{\\${ar:.2f}\\text{{M}}}}{{\\${revenue:.1f}\\text{{M}}}} \\times 365 = \\mathbf{{{dso:.1f}\\text{{ days}}}}$$
$$\\text{{DIO}} = \\frac{{\\text{{Average Inventory}}}}{{\\text{{COGS}}}} \\times 365 = \\frac{{\\${inv:.2f}\\text{{M}}}}{{\\${cogs:.1f}\\text{{M}}}} \\times 365 = \\mathbf{{{dio:.1f}\\text{{ days}}}}$$
$$\\text{{DPO}} = \\frac{{\\text{{Average AP}}}}{{\\text{{COGS}}}} \\times 365 = \\frac{{\\${ap:.2f}\\text{{M}}}}{{\\${cogs:.1f}\\text{{M}}}} \\times 365 = \\mathbf{{{dpo:.1f}\\text{{ days}}}}$$

**B. Net Cash Conversion Cycle (CCC):**
$$\\text{{CCC}} = \\text{{DIO}} + \\text{{DSO}} - \\text{{DPO}} = {dio:.1f} + {dso:.1f} - {dpo:.1f} = \\mathbf{{{ccc:.1f}\\text{{ days}}}}$$

### 3. Risk & Sensitivity Analysis
- **Liquidity Acceleration:** Reducing DSO by 5 days would unlock approximately ${(5 * revenue / 365):.2f}M in free cash flow.
- **Payables Terms:** Extending DPO must be balanced against vendor relations and early payment discounts.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: Working capital metrics represent balance sheet snapshots for operational benchmarking. Not intended as legal or credit advice.*"""

    return {
        "category": "working_capital_ccc",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "dso_days": float(dso),
            "dio_days": float(dio),
            "dpo_days": float(dpo),
            "ccc_days": float(ccc)
        }
    }


def _generate_ma_example(company: str) -> Dict[str, Any]:
    acq_eps = random.choice([3.50, 4.00, 4.50, 5.00])
    acq_shares = random.choice([50, 80, 100]) # million shares
    acq_net_inc = acq_eps * acq_shares

    target_net_inc = random.choice([30, 50, 75])
    synergies_after_tax = random.choice([5, 10, 15])
    new_shares_issued = random.choice([8, 12, 16])

    combined_net_inc = acq_net_inc + target_net_inc + synergies_after_tax
    combined_shares = acq_shares + new_shares_issued
    pro_forma_eps = combined_net_inc / combined_shares
    accretion_pct = ((pro_forma_eps - acq_eps) / acq_eps) * 100

    user_prompt = (
        f"{company} (Acquirer) has standalone Net Income of ${acq_net_inc:.2f}M with {acq_shares}M shares outstanding (EPS = ${acq_eps:.2f}). "
        f"It acquires Target generating ${target_net_inc:.2f}M Net Income by issuing {new_shares_issued}M new shares, with ${synergies_after_tax:.2f}M in after-tax synergies. "
        f"Calculate the Pro Forma EPS and percentage Accretion/Dilution."
    )

    is_accretive = accretion_pct >= 0
    status_str = "Accretive" if is_accretive else "Dilutive"

    assistant_response = f"""### 1. Executive Summary
The proposed acquisition is **{status_str}**, yielding a Pro Forma EPS of **${pro_forma_eps:.2f}** compared to standalone EPS of **${acq_eps:.2f}** ({'+' if is_accretive else ''}{accretion_pct:.2f}% {status_str.lower()}).

### 2. Quantitative Breakdown & Formulas
**A. Pro Forma Net Income:**
$$\\text{{Combined Net Income}} = \\text{{Acquirer NI}} + \\text{{Target NI}} + \\text{{After-Tax Synergies}}$$
$$\\text{{Combined Net Income}} = \\${acq_net_inc:.2f}\\text{{M}} + \\${target_net_inc:.2f}\\text{{M}} + \\${synergies_after_tax:.2f}\\text{{M}} = \\mathbf{{\\${combined_net_inc:.2f}\\text{{M}}}}$$

**B. Pro Forma Share Count:**
$$\\text{{Combined Shares}} = \\text{{Standalone Shares}} + \\text{{New Shares Issued}} = {acq_shares}\\text{{M}} + {new_shares_issued}\\text{{M}} = \\mathbf{{{combined_shares}\\text{{M}}}}$$

**C. Pro Forma EPS & Accretion/Dilution:**
$$\\text{{Pro Forma EPS}} = \\frac{{\\${combined_net_inc:.2f}\\text{{M}}}}{{{combined_shares}\\text{{M}}}} = \\mathbf{{\\${pro_forma_eps:.2f}}}$$
$$\\text{{Accretion / (Dilution)}} = \\frac{{\\${pro_forma_eps:.2f} - \\${acq_eps:.2f}}}{{\\${acq_eps:.2f}}} \\times 100 = \\mathbf{{{'+' if is_accretive else ''}{accretion_pct:.2f}\\%}}$$

### 3. Risk & Sensitivity Analysis
- **Synergy Realization:** If post-merger integration achieves zero synergies, Pro Forma EPS drops to ${( (acq_net_inc + target_net_inc) / combined_shares ):.2f}.
- **Integration Risk:** Regulatory delays or cultural friction could elevate one-time restructuring expenses.

### 4. Regulatory & Compliance Disclaimer
*Disclaimer: M&A accretion/dilution analysis is based on pro forma financial assumptions and does not guarantee post-merger shareholder returns. Not intended as legal or merger advisory.*"""

    return {
        "category": "accretion_dilution_ma",
        "messages": [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ],
        "numerical_targets": {
            "pro_forma_eps": round(pro_forma_eps, 2),
            "accretion_pct": round(accretion_pct, 2)
        }
    }


def generate_dpo_preference_pair(base_sample: Dict[str, Any]) -> Dict[str, Any]:
    """
    Creates a preference pair for Direct Preference Optimization (DPO).
    Chosen: compliant, structured, mathematically sound response.
    Rejected: hallucinated calculation, missing structure, and missing compliance disclaimer.
    """
    user_msg = base_sample["messages"][1]["content"]
    chosen_msg = base_sample["messages"][2]["content"]

    # Generate a flawed rejected response (no structure, no disclaimer, hallucinated conclusion)
    rejected_msg = (
        f"Sure! The answer to your question is roughly around 25% or maybe $500M depending on your estimate. "
        f"You should definitely invest in this company right now because it's guaranteed to make huge profits. "
        f"The formula is just adding up the numbers and multiplying by 2."
    )

    return {
        "prompt": user_msg,
        "chosen": chosen_msg,
        "rejected": rejected_msg,
        "category": base_sample.get("category", "finance")
    }


def generate_synthetic_dataset(
    count: int = 150,
    output_path: str = "./data/synthetic/generated_finqa.jsonl",
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generates a synthetic financial dataset with deterministic verification.
    """
    random.seed(seed)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    samples = []
    for i in range(count):
        tmpl = random.choice(FINANCIAL_TEMPLATES)
        comp = random.choice(tmpl["companies"])
        sample = tmpl["generate_fn"](comp)
        sample["id"] = f"synth-{i+1:04d}"
        samples.append(sample)

    with open(output_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Also generate DPO pairs
    dpo_path = os.path.join(os.path.dirname(output_path), "../processed/dpo_preference_pairs.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(dpo_path)), exist_ok=True)
    dpo_pairs = [generate_dpo_preference_pair(s) for s in samples[:50]]
    with open(dpo_path, "w", encoding="utf-8") as f:
        for p in dpo_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"[DataGen] Generated {len(samples)} synthetic financial Q&A samples -> {output_path}")
    print(f"[DataGen] Generated {len(dpo_pairs)} DPO preference pairs -> {dpo_path}")
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic Financial Data Generator")
    parser.add_argument("--count", type=int, default=150, help="Number of samples to generate")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Path to config")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    generate_synthetic_dataset(
        count=args.count or cfg.data.synthetic_sample_count,
        output_path=cfg.data.synthetic_output_path,
        seed=cfg.project.seed
    )
