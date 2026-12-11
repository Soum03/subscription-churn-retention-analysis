import pandas as pd, numpy as np, statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

df = pd.read_csv('../data/raw/synthetic_customer_behavior_and_churn.csv')
df['signup_date'] = pd.to_datetime(df['signup_date'])
df['signup_year'] = df.signup_date.dt.year
df['signup_month_start'] = df.signup_date.dt.to_period('M').dt.to_timestamp()

# ---- out-of-fold risk scores (same spec as the prediction notebook: leakage-safe features, logistic C=0.003) ----
num = ['age', 'monthly_charges', 'tenure_months']
cat = ['gender', 'region', 'income_level', 'subscription_type', 'payment_method', 'contract_type', 'promotional_response', 'discount_used']
pipe = Pipeline([('p', ColumnTransformer([('n', StandardScaler(), num), ('c', OneHotEncoder(handle_unknown='ignore'), cat)])), ('m', LogisticRegression(C=0.003, max_iter=5000))])
df['risk_score'] = cross_val_predict(pipe, df[num + cat], df.churn, cv=StratifiedKFold(5, shuffle=True, random_state=42), method='predict_proba')[:, 1]
df['risk_decile'] = 10 - pd.qcut(df.risk_score.rank(method='first'), 10, labels=False)   # 1 = highest risk
df['risk_band'] = np.select([df.risk_score >= 0.30, df.risk_score >= 0.20], ['High', 'Medium'], 'Low')

# ---- tidy customer table ----
c = pd.DataFrame({
    'customer_id': df.customer_id,
    'signup_date': df.signup_date.dt.date,
    'signup_month': df.signup_month_start.dt.date,
    'signup_year': df.signup_year,
    'tenure_months': df.tenure_months,
    'plan': df.subscription_type.str.title(),
    'contract_type': df.contract_type.str.title(),
    'region': df.region,
    'income_level': df.income_level.str.title(),
    'promotional_response': df.promotional_response.str.title(),
    'monthly_charges': df.monthly_charges.round(2),
    'churn_flag': df.churn,
    'churn_status': np.where(df.churn == 1, 'Churned', 'Active'),
    'segment': df.contract_type.str.title() + ' | ' + df.signup_year.astype(str),
    'usage_frequency': df.usage_frequency.str.title(),
    'satisfaction_score': df.satisfaction_score,
    'support_tickets': df.number_of_support_tickets,
    'tickets_bucket': pd.cut(df.number_of_support_tickets, [-1, 1, 3, 5, 99], labels=['0-1', '2-3', '4-5', '6+']).astype(str),
    'tickets_bucket_order': pd.cut(df.number_of_support_tickets, [-1, 1, 3, 5, 99], labels=[1, 2, 3, 4]).astype(int),
    'last_login_days_ago': df.last_login_days_ago,
    'login_bucket': pd.cut(df.last_login_days_ago, [-1, 14, 29, 44, 999], labels=['0-14 days', '15-29 days', '30-44 days', '45+ days']).astype(str),
    'login_bucket_order': pd.cut(df.last_login_days_ago, [-1, 14, 29, 44, 999], labels=[1, 2, 3, 4]).astype(int),
    'risk_score': df.risk_score.round(4),
    'risk_decile': df.risk_decile.astype(int),
    'risk_band': df.risk_band,
    'risk_band_order': df.risk_band.map({'High': 1, 'Medium': 2, 'Low': 3}),
})

# ---- drivers (logistic regression, with intercept) ----
d = pd.get_dummies(df, columns=['contract_type', 'subscription_type', 'usage_frequency'], drop_first=True, dtype=int)
cols = ['last_login_days_ago', 'satisfaction_score', 'number_of_support_tickets', 'tenure_months', 'contract_type_yearly', 'subscription_type_premium', 'subscription_type_standard', 'usage_frequency_low', 'usage_frequency_medium']
X = sm.add_constant(d[cols].astype(float)); r = sm.Logit(df.churn, X).fit(disp=0)
ci = r.conf_int(); ame = r.get_margeff().summary_frame()['dy/dx'] * 100
lab = {'last_login_days_ago': ('Days since last login (per day)', 'Raises odds about 10% per extra day away'),
       'satisfaction_score': ('Satisfaction score (per point)', 'Cuts odds about 76% per extra point'),
       'number_of_support_tickets': ('Support tickets (per ticket)', 'Nearly doubles odds per extra ticket'),
       'tenure_months': ('Tenure (per month)', 'Cuts odds about 5% per extra month'),
       'contract_type_yearly': ('Yearly contract (vs monthly)', 'About 76% lower odds than monthly'),
       'subscription_type_premium': ('Premium plan (vs basic)', 'About 39% lower odds than basic'),
       'subscription_type_standard': ('Standard plan (vs basic)', 'No significant difference from basic'),
       'usage_frequency_low': ('Low usage (vs high)', 'Lower odds once login recency is controlled for'),
       'usage_frequency_medium': ('Medium usage (vs high)', 'Lower odds once login recency is controlled for')}
rows = []
for k in cols:
    p = r.pvalues[k]; orr = float(np.exp(r.params[k]))
    rows.append({'predictor': k, 'label': lab[k][0], 'odds_ratio': round(orr, 3), 'ci_low': round(float(np.exp(ci.loc[k, 0])), 3), 'ci_high': round(float(np.exp(ci.loc[k, 1])), 3),
                 'p_value': round(float(p), 4), 'avg_change_pct_points': round(float(ame[k]), 2),
                 'direction': 'Not significant' if p >= 0.05 else ('Raises churn' if orr > 1 else 'Lowers churn'), 'reading': lab[k][1]})
drivers = pd.DataFrame(rows).sort_values('odds_ratio', ascending=False).reset_index(drop=True)

# ---- scenario: 2024 signups churn at earlier-cohort rates within each contract type ----
sc = []
for ct in ['monthly', 'yearly']:
    prev = df[(df.signup_year < 2024) & (df.contract_type == ct)].churn.mean()
    s = df[(df.signup_year == 2024) & (df.contract_type == ct)]
    saved = (s.churn.mean() - prev) * len(s); avg = s.monthly_charges.mean()
    sc.append({'contract_type': ct.title(), 'earlier_cohort_churn_rate': round(prev, 4), 'churn_rate_2024': round(s.churn.mean(), 4), 'customers_2024': len(s),
               'avg_monthly_charge_2024': round(avg, 2), 'customers_saved': round(saved), 'mrr_saved_per_month': round(saved * avg), 'mrr_saved_per_year': round(saved * avg * 12)})
scenario = pd.DataFrame(sc)

model = pd.DataFrame([
    ['Model', 'Logistic regression (recalibrated), leakage-safe features', ''],
    ['Test ROC-AUC', '0.737', '95% interval 0.718 to 0.756'],
    ['Test PR-AUC', '0.542', 'No-skill baseline 0.319'],
    ['Precision at 0.30 threshold', '48.3%', ''],
    ['Recall at 0.30 threshold', '69.5%', ''],
    ['Customers flagged', '46%', '1,376 of 3,000 test customers'],
    ['Riskiest decile churn rate (test)', '66%', '2.1x the 31.9% average'],
    ['ROC-AUC if behaviour fields are valid', '0.97', 'Upper bound only; timing of those fields is unconfirmed'],
], columns=['metric', 'value', 'note'])

dd = pd.DataFrame([
    ['customer_id', 'Unique customer identifier', 'Source data'],
    ['signup_date / signup_month / signup_year', 'When the customer signed up; month is the first day of that month', 'Source data (month and year derived)'],
    ['tenure_months', 'Months from signup to the data snapshot (not time to churn)', 'Source data'],
    ['plan', 'Basic, Standard or Premium', 'Source data'],
    ['contract_type', 'Monthly or Yearly', 'Source data'],
    ['region, income_level, promotional_response', 'Customer attributes', 'Source data'],
    ['monthly_charges', 'Monthly price the customer pays; the basis for every revenue figure', 'Source data'],
    ['churn_flag / churn_status', '1 / Churned if the customer has churned at the snapshot, else 0 / Active. There is no churn date', 'Source data'],
    ['segment', 'Contract type and signup year, e.g. Monthly | 2024', 'Derived'],
    ['usage_frequency, satisfaction_score, support_tickets, last_login_days_ago', 'Behaviour fields. Their timing relative to churn is unconfirmed, so treat them as descriptive, not as early-warning signals', 'Source data'],
    ['tickets_bucket, login_bucket (+ _order columns)', 'Bucketed versions for charts. Use the _order column to sort the bucket labels', 'Derived'],
    ['risk_score', 'Cross-validated probability that a customer looks like a churner (logistic regression, leakage-safe features, 5-fold, seed 42). Every score is out-of-sample', 'Model'],
    ['risk_decile', '1 = highest-risk 10% of customers, 10 = lowest', 'Model'],
    ['risk_band', 'High if risk_score >= 0.30, Medium if 0.20 to 0.30, Low below 0.20', 'Model (0.30 is the notebook operating threshold)'],
    ['Drivers sheet', 'Logistic regression odds ratios, confidence intervals, p-values and average change in churn probability', 'Statistical analysis notebook'],
    ['Scenario sheet', 'Illustrative: lost revenue if 2024 signups churned at earlier-cohort rates within each contract type', 'Revenue analysis in the project report'],
], columns=['column', 'description', 'origin'])

readme = pd.DataFrame({'Churn dashboard data pack': [
    'Synthetic subscription data (15,000 customers). Results describe simulated data, not a real company.',
    '',
    'Sheets: Customers (one row per customer, the main table), Drivers, Scenario, Model_Summary, Data_Dictionary.',
    'In Power BI: Get data > Excel workbook > tick Customers, Drivers, Scenario and Model_Summary. No relationships are needed.',
    'Revenue = monthly_charges. "Lost" revenue is the monthly charge of customers whose churn_flag = 1.',
    'risk_score is cross-validated on all 15,000 customers, so the decile churn rates differ slightly from the test-set figures in the report.',
]})

with pd.ExcelWriter('Churn_PowerBI_Data_Pack.xlsx', engine='openpyxl', datetime_format='yyyy-mm-dd', date_format='yyyy-mm-dd') as w:
    readme.to_excel(w, 'README', index=False)
    c.to_excel(w, 'Customers', index=False)
    drivers.to_excel(w, 'Drivers', index=False)
    scenario.to_excel(w, 'Scenario', index=False)
    model.to_excel(w, 'Model_Summary', index=False)
    dd.to_excel(w, 'Data_Dictionary', index=False)
    from openpyxl.styles import Font, PatternFill, Alignment
    for ws in w.book.worksheets:
        for cell in ws[1]:
            cell.font = Font(bold=True, color='FFFFFF'); cell.fill = PatternFill('solid', fgColor='1F3864'); cell.alignment = Alignment(vertical='center')
        ws.freeze_panes = 'A2'
        for col in ws.columns:
            width = min(max(len(str(x.value)) if x.value is not None else 0 for x in list(col)[:300]) + 3, 70)
            ws.column_dimensions[col[0].column_letter].width = max(width, 10)
c.to_csv('customers.csv', index=False)
c.to_pickle('c.pkl'); drivers.to_pickle('drivers.pkl'); scenario.to_pickle('scenario.pkl')
print(c.shape); print(drivers[['label','odds_ratio','p_value','avg_change_pct_points','direction']].to_string()); print(scenario.to_string())
