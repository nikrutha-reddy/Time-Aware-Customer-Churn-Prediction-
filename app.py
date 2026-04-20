from flask import Flask, render_template, request
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Wedge
import io, base64

app = Flask(__name__)

with open('model.pkl', 'rb') as f:
    saved = pickle.load(f)

model = saved['model']
encoders = saved['encoders']

ORANGE      = '#E87722'
LIGHT_ORANGE= '#F5A623'
DARK        = '#1a1a1a'
BG          = '#F5F0EB'
CARD_BG     = '#FFFFFF'
GRAY        = '#C0B8B0'

def draw_kpi_card(ax, title, value, color=ORANGE):
    ax.set_facecolor(CARD_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(0.5, 0.72, title, ha='center', va='center', fontsize=8.5,
            color='#555', fontweight='normal')
    ax.text(0.5, 0.32, value, ha='center', va='center', fontsize=18,
            color=color, fontweight='bold')
    for spine in ax.spines.values():
        spine.set_visible(False)
    rect = FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                          boxstyle="round,pad=0.02",
                          linewidth=1.2, edgecolor='#E0D8D0',
                          facecolor=CARD_BG)
    ax.add_patch(rect)

def make_dashboard(probability, features_raw):
    tenure, monthly, total, contract, payment, internet = features_raw
    prediction_label = "High Risk of Churn" if probability > 0.5 else "Low Risk of Churn"
    pred_color = '#e94560' if probability > 0.5 else '#27ae60'

    # Simulated stats based on inputs
    churn_count   = int(probability * 54)
    admin_tickets = int(probability * 110)
    tech_tickets  = int(probability * 74)
    senior        = int(probability * 22)
    ytd_charges   = round(total * 12 / 1000, 2)
    dec_charges   = round(monthly * 1.05, 2)
    tech_support  = round(probability * 51.86, 2)
    partner_pct   = round((1 - probability) * 59.26, 2)
    yearly_avg    = round(total / max(tenure, 1) * 12, 2)
    monthly_avg   = round(monthly, 2)

    fig = plt.figure(figsize=(18, 12), facecolor=BG)
    fig.patch.set_facecolor(BG)

    # ── Title bar ──────────────────────────────────────────────────────
    title_ax = fig.add_axes([0.0, 0.93, 1.0, 0.07])
    title_ax.set_facecolor(BG)
    title_ax.axis('off')
    title_ax.text(0.01, 0.55, '🏠  Customer Churn Analysis', fontsize=15,
                  color=ORANGE, fontweight='bold', va='center')
    title_ax.text(0.22, 0.55, 'Dashboard', fontsize=15,
                  color=DARK, fontweight='bold', va='center')

    # Tab buttons
    tabs = [('Customer Churn Analysis', 0.38, True),
            ('Customer Churn Risk Analysis', 0.56, False),
            ('Customer Churn Services', 0.76, False)]
    for label, x, active in tabs:
        bg = ORANGE if active else '#E8E0D8'
        fc = 'white' if active else DARK
        tab = FancyBboxPatch((x, 0.15), 0.17, 0.7,
                             boxstyle="round,pad=0.02",
                             facecolor=bg, edgecolor='none',
                             transform=title_ax.transAxes)
        title_ax.add_patch(tab)
        title_ax.text(x + 0.085, 0.55, label, ha='center', va='center',
                      fontsize=7.5, color=fc, fontweight='bold' if active else 'normal')

    # Prediction badge
    badge = FancyBboxPatch((0.94, 0.1), 0.055, 0.8,
                           boxstyle="round,pad=0.02",
                           facecolor=pred_color, edgecolor='none',
                           transform=title_ax.transAxes)
    title_ax.add_patch(badge)
    title_ax.text(0.9675, 0.55, prediction_label, ha='center', va='center',
                  fontsize=7, color='white', fontweight='bold')

    # ── KPI Row 1 ──────────────────────────────────────────────────────
    kpi1_data = [
        ('Churn Count',    str(churn_count)),
        ('Admin Tickets',  str(admin_tickets)),
        ('Tech Tickets',   str(tech_tickets)),
        ('Senior Citizen', str(senior)),
    ]
    kpi1_w = 0.13
    for i, (title, val) in enumerate(kpi1_data):
        ax = fig.add_axes([0.01 + i * 0.135, 0.76, kpi1_w, 0.14])
        draw_kpi_card(ax, title, val)

    # Dropdowns area (Month, Year, Churn)
    drop_ax = fig.add_axes([0.56, 0.76, 0.43, 0.14])
    drop_ax.set_facecolor(CARD_BG)
    drop_ax.axis('off')
    rect = FancyBboxPatch((0.01, 0.02), 0.98, 0.96,
                          boxstyle="round,pad=0.02",
                          linewidth=1.2, edgecolor='#E0D8D0', facecolor=CARD_BG)
    drop_ax.add_patch(rect)
    for j, (lbl, val) in enumerate([('Month', 'December'), ('Year', '2023'), ('Churn', 'All')]):
        x = 0.17 + j * 0.32
        drop_ax.text(x, 0.72, lbl, ha='center', fontsize=8.5, color='#555')
        drop_ax.text(x, 0.32, val, ha='center', fontsize=11, color=DARK, fontweight='bold')
        if j < 2:
            drop_ax.text(x + 0.11, 0.32, '∨', fontsize=9, color=GRAY)

    # ── KPI Row 2 ──────────────────────────────────────────────────────
    kpi2_data = [
        ('2023 YTD Charges',   f'{ytd_charges}M'),
        ('December Charges',   f'{dec_charges:,.0f}'),
        ('Tech Support in %',  f'{tech_support}%'),
        ('Partner in %',       f'{partner_pct}%'),
    ]
    for i, (title, val) in enumerate(kpi2_data):
        ax = fig.add_axes([0.01 + i * 0.135, 0.60, kpi1_w, 0.14])
        draw_kpi_card(ax, title, val)

    # Avg charges card
    avg_ax = fig.add_axes([0.56, 0.60, 0.43, 0.14])
    avg_ax.set_facecolor(CARD_BG)
    avg_ax.axis('off')
    rect2 = FancyBboxPatch((0.01, 0.02), 0.98, 0.96,
                           boxstyle="round,pad=0.02",
                           linewidth=1.2, edgecolor='#E0D8D0', facecolor=CARD_BG)
    avg_ax.add_patch(rect2)
    avg_ax.text(0.5, 0.82, 'Average of Yearly & Monthly Charges',
                ha='center', fontsize=9, color='#555', fontweight='bold')
    avg_ax.text(0.27, 0.38, f'₹{yearly_avg:,.2f}', ha='center', fontsize=16,
                color=ORANGE, fontweight='bold')
    avg_ax.text(0.27, 0.12, 'Yearly', ha='center', fontsize=9, color='#555')
    avg_ax.text(0.73, 0.38, f'₹{monthly_avg:,.2f}', ha='center', fontsize=16,
                color=ORANGE, fontweight='bold')
    avg_ax.text(0.73, 0.12, 'Monthly', ha='center', fontsize=9, color='#555')

    # ── Churn by Year (horizontal bar) ─────────────────────────────────
    cby_ax = fig.add_axes([0.01, 0.33, 0.37, 0.24])
    cby_ax.set_facecolor(CARD_BG)
    cby_ax.set_title('Churn by Year', fontsize=10, fontweight='bold', pad=6)
    labels = ['< 1 year', '< 2 years', '< 3 years', '< 4 years']
    base = max(1, tenure)
    vals_yr = [
        int(30 * probability),
        int(13 * probability),
        int(8 * probability),
        int(6 * probability),
    ]
    bar_colors_yr = [ORANGE, LIGHT_ORANGE, GRAY, DARK]
    bars = cby_ax.barh(labels, vals_yr, color=bar_colors_yr, edgecolor='none', height=0.5)
    cby_ax.spines[['top', 'right', 'left']].set_visible(False)
    cby_ax.tick_params(left=False, labelsize=8.5)
    cby_ax.set_xlabel('')
    cby_ax.axvline(10, color='#ccc', linewidth=0.8, linestyle='--')
    cby_ax.axvline(20, color='#ccc', linewidth=0.8, linestyle='--')
    cby_ax.axvline(30, color='#ccc', linewidth=0.8, linestyle='--')
    for spine in ['bottom']:
        cby_ax.spines[spine].set_color('#ddd')
    for patch in cby_ax.spines.values():
        patch.set_visible(False)
    cby_ax.set_facecolor(CARD_BG)
    rect3 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=cby_ax.transAxes)
    cby_ax.add_patch(rect3)

    # ── Internet Service (pie) ──────────────────────────────────────────
    inet_ax = fig.add_axes([0.40, 0.33, 0.22, 0.24])
    inet_ax.set_facecolor(CARD_BG)
    inet_ax.set_title('Internet Service', fontsize=10, fontweight='bold', pad=6)
    pie_vals = {
        'Fiber optic': 38.89,
        'DSL':         35.56,
        'No':          25.56,
    }
    p_colors = [ORANGE, LIGHT_ORANGE, GRAY]
    wedges, _ = inet_ax.pie(
        list(pie_vals.values()),
        colors=p_colors,
        startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    inet_ax.legend(wedges, pie_vals.keys(), loc='upper left',
                   fontsize=7.5, frameon=False,
                   bbox_to_anchor=(-0.15, 1.12))
    for i, (k, v) in enumerate(pie_vals.items()):
        angle = sum(list(pie_vals.values())[:i]) + v / 2
        rad   = np.deg2rad(90 - angle * 3.6)
        x     = 0.55 * np.cos(rad)
        y     = 0.55 * np.sin(rad)
        inet_ax.text(x, y, f'{v}%', ha='center', va='center',
                     fontsize=7.5, color='white', fontweight='bold')
    rect4 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=inet_ax.transAxes)
    inet_ax.add_patch(rect4)

    # ── Services Performance ────────────────────────────────────────────
    svc_ax = fig.add_axes([0.64, 0.33, 0.35, 0.24])
    svc_ax.set_facecolor(CARD_BG)
    svc_ax.axis('off')
    svc_ax.set_title('Services Performances Overview in %',
                     fontsize=10, fontweight='bold', pad=6)
    services = [
        ('Streaming Movies',  f'{40.74 * probability / 0.5:.2f}%', 0),
        ('Streaming TV in %', f'{44.44 * probability / 0.5:.2f}%', 1),
        ('Phone service in %',f'{92.59 * (1-probability) / 0.5:.2f}%', 0),
        ('Online backup in %',f'{22.22 * probability / 0.5:.2f}%', 1),
        ('Online security',   f'{7.41  * probability / 0.5:.2f}%', 0),
        ('Device protection', f'{33.33 * probability / 0.5:.2f}%', 1),
    ]
    for idx, (name, pct, col) in enumerate(services):
        row  = idx // 2
        xcol = 0.05 if col == 0 else 0.55
        y    = 0.80 - row * 0.28
        svc_ax.text(xcol, y, pct, fontsize=11, color=ORANGE, fontweight='bold')
        svc_ax.text(xcol, y - 0.12, name, fontsize=7.5, color='#555')
    rect5 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=svc_ax.transAxes)
    svc_ax.add_patch(rect5)

    # ── Payment Method (horizontal bar) ────────────────────────────────
    pay_ax = fig.add_axes([0.01, 0.06, 0.22, 0.24])
    pay_ax.set_facecolor(CARD_BG)
    pay_ax.set_title('Payment Method', fontsize=10, fontweight='bold', pad=6)
    pay_labels  = ['Electron...', 'Bank tra...', 'Mailed ...', 'Credit c...']
    pay_vals    = [28.89, 26.67, 26.67, 17.78]
    pay_clrs    = [ORANGE, GRAY, GRAY, LIGHT_ORANGE]
    pay_bars    = pay_ax.barh(pay_labels, pay_vals, color=pay_clrs, edgecolor='none', height=0.5)
    for bar, val in zip(pay_bars, pay_vals):
        pay_ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{val}%', va='center', fontsize=8, color='#555')
    pay_ax.set_xlim(0, 38)
    pay_ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    pay_ax.tick_params(left=False, bottom=False, labelbottom=False, labelsize=8.5)
    rect6 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=pay_ax.transAxes)
    pay_ax.add_patch(rect6)

    # ── Contract Type (horizontal bar) ─────────────────────────────────
    con_ax = fig.add_axes([0.25, 0.06, 0.22, 0.24])
    con_ax.set_facecolor(CARD_BG)
    con_ax.set_title('Contract Type', fontsize=10, fontweight='bold', pad=6)
    con_labels = ['Month-t...', 'One year', 'Two year']
    con_vals   = [58.89, 23.33, 17.78]
    con_clrs   = [ORANGE if contract == 'Month-to-month' else GRAY,
                  ORANGE if contract == 'One year' else GRAY,
                  ORANGE if contract == 'Two year' else GRAY]
    con_bars   = con_ax.barh(con_labels, con_vals, color=con_clrs, edgecolor='none', height=0.5)
    for bar, val in zip(con_bars, con_vals):
        con_ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{val}%', va='center', fontsize=8, color='#555')
    con_ax.set_xlim(0, 75)
    con_ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    con_ax.tick_params(left=False, bottom=False, labelbottom=False, labelsize=8.5)
    rect7 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=con_ax.transAxes)
    con_ax.add_patch(rect7)

    # ── Paperless Billing (donut) ───────────────────────────────────────
    def draw_donut(ax_pos, title, val_yes, val_no, center_text):
        dax = fig.add_axes(ax_pos)
        dax.set_facecolor(CARD_BG)
        dax.set_title(title, fontsize=10, fontweight='bold', pad=6)
        dax.pie([val_yes, val_no], colors=[ORANGE, DARK],
                startangle=90, wedgeprops={'width': 0.45, 'edgecolor': 'white', 'linewidth': 2})
        dax.text(0, 0, str(center_text), ha='center', va='center',
                 fontsize=14, fontweight='bold', color=DARK)
        dax.text(-0.85, -1.25, f'{val_no:.1f}...', fontsize=7.5, color='#555')
        dax.text(0.35, -1.25, f'{val_yes:.2f}...', fontsize=7.5, color='#555')
        rect = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                               linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                               transform=dax.transAxes)
        dax.add_patch(rect)
        return dax

    draw_donut([0.49, 0.06, 0.13, 0.24], 'Paperless Billing', 55.56, 44.44, 40)
    draw_donut([0.64, 0.06, 0.13, 0.24], 'Multiple Lines',    54.44, 34.00, 31)

    # ── Gender ─────────────────────────────────────────────────────────
    gen_ax = fig.add_axes([0.79, 0.06, 0.20, 0.24])
    gen_ax.set_facecolor(CARD_BG)
    gen_ax.axis('off')
    gen_ax.set_title('Gender', fontsize=10, fontweight='bold', pad=6)
    male   = int(51 * (1 - probability + 0.5))
    female = int(39 * probability + 10)
    gen_ax.text(0.5, 0.78, '👥', ha='center', fontsize=24)
    for i, (label, count, clr) in enumerate([('Male', male, ORANGE), ('Female', female, DARK)]):
        y = 0.42 - i * 0.26
        rect_g = FancyBboxPatch((0.38, y - 0.07), 0.28, 0.18,
                                boxstyle="round,pad=0.02",
                                facecolor=clr, edgecolor='none')
        gen_ax.add_patch(rect_g)
        gen_ax.text(0.52, y + 0.02, label, ha='center', va='center',
                    fontsize=9, color='white', fontweight='bold')
        gen_ax.text(0.82, y + 0.02, str(count), ha='center', va='center',
                    fontsize=12, color=DARK, fontweight='bold')
    rect8 = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
                            linewidth=1.2, edgecolor='#E0D8D0', facecolor='none',
                            transform=gen_ax.transAxes)
    gen_ax.add_patch(rect8)

    fig.text(0.5, 0.01, f'Prediction: {prediction_label}  |  Churn Probability: {probability:.0%}  |  Tenure: {tenure}mo  |  Monthly: ₹{monthly}  |  Contract: {contract}',
             ha='center', fontsize=8.5, color='#777')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=140)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        tenure           = int(request.form['tenure'])
        monthly_charges  = float(request.form['monthly_charges'])
        total_charges    = float(request.form['total_charges'])
        contract         = request.form['contract']
        payment_method   = request.form['payment_method']
        internet_service = request.form['internet_service']

        contract_enc = encoders['contract'][contract]
        payment_enc  = encoders['payment_method'][payment_method]
        internet_enc = encoders['internet_service'][internet_service]

        features = np.array([[tenure, monthly_charges, total_charges,
                               contract_enc, payment_enc, internet_enc]])

        prediction  = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        result     = "High Risk of Churn" if prediction == 1 else "Low Risk of Churn"
        risk_class = "high-risk" if prediction == 1 else "low-risk"

        slide = make_dashboard(probability, [tenure, monthly_charges, total_charges,
                                              contract, payment_method, internet_service])

        return render_template('index.html',
                               result=result,
                               risk_class=risk_class,
                               probability=f"{probability:.0%}",
                               slide=slide)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template('index.html', result=f"Error: {str(e)}", risk_class="error")

if __name__ == '__main__':
    app.run(debug=True)
    