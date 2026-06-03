"""
House Price Prediction - Web App
Run: python app.py  |  flask run
Open: http://127.0.0.1:5000
"""

import os
import json
from flask import Flask, render_template, request, jsonify, send_file, Response
from io import BytesIO

app = Flask(__name__, static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Load model once at startup
_model = None
_preprocessor = None

def get_model():
    global _model, _preprocessor
    if _model is None:
        try:
            from inference import load_model
            _model, _preprocessor = load_model()
        except Exception:
            pass
    return _model, _preprocessor


def _parse_input(data):
    """Convert form values to correct types for inference."""
    for k, v in data.items():
        if v == '' or v is None:
            data[k] = None
            continue
        if k in ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 'OverallCond', 'YearBuilt', 'KitchenAbvGr']:
            data[k] = int(float(v))
        elif k == 'GarageCars':
            data[k] = float(v)
    return data


@app.route('/')
def index():
    from inference import INPUT_SCHEMA, DEFAULT_INPUT
    return render_template('index.html', schema=INPUT_SCHEMA, defaults=DEFAULT_INPUT)


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        from inference import predict_price
        model, preprocessor = get_model()
        if model is None:
            return jsonify({'error': 'Model not loaded. Run house_price_regression.py first.'}), 500
        data = request.get_json() or request.form.to_dict()
        if not data:
            return jsonify({'error': 'No input data'}), 400
        data = _parse_input(data)
        price = predict_price(data, model, preprocessor)
        return jsonify({'predicted_price': round(price, 2), 'currency': 'USD'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/metrics')
def metrics():
    """Return model evaluation metrics (test set)."""
    path = os.path.join('saved_models', 'metrics.json')
    if not os.path.exists(path):
        return jsonify({'error': 'Metrics not found. Run house_price_regression.py first.'}), 404
    try:
        with open(path) as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/plots')
def plots():
    """Return list of plot image URLs for the frontend."""
    plots_dir = os.path.join(app.static_folder or 'static', 'plots')
    plot_names = ['ml_pipeline_plots.png', 'actual_vs_predicted.png']
    result = []
    for n in plot_names:
        p = os.path.join(plots_dir, n)
        if os.path.exists(p):
            result.append({'name': n.replace('.png', '').replace('_', ' ').title(), 'url': f'/static/plots/{n}'})
    return jsonify({'plots': result})


@app.route('/api/report')
def report():
    """Generate HTML report for viewing / Print to PDF. Query params: feature values."""
    from inference import INPUT_SCHEMA, DEFAULT_INPUT, predict_price
    from datetime import datetime

    data = request.args.to_dict()
    if not data:
        return '<h1>No input data</h1><p>Submit a prediction first, then use "View & Download Report".</p>', 400

    data = _parse_input(data)
    for k, v in DEFAULT_INPUT.items():
        if k not in data or data[k] is None or data[k] == '':
            data[k] = v

    try:
        model, preprocessor = get_model()
        if model is None:
            return '<h1>Model not loaded</h1><p>Run house_price_regression.py first.</p>', 500
        price = predict_price(data, model, preprocessor)
    except Exception as e:
        return f'<h1>Prediction error</h1><p>{e}</p>', 500

    # Load metrics
    metrics_data = {}
    path = os.path.join('saved_models', 'metrics.json')
    if os.path.exists(path):
        with open(path) as f:
            metrics_data = json.load(f)

    # Build HTML report
    html = f'''<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><title>House Price Prediction Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 700px; margin: 2rem auto; padding: 1rem; }}
  h1 {{ color: #1e3a5f; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.5rem; }}
  h2 {{ color: #2e5a8a; font-size: 1.125rem; margin-top: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.5rem 0; }}
  th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  .price {{ font-size: 2rem; font-weight: 700; color: #1e3a5f; margin: 1rem 0; }}
  .metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem; margin: 1rem 0; }}
  .metric {{ background: #f8fafc; padding: 0.75rem; border-radius: 8px; text-align: center; }}
  .metric .val {{ font-weight: 700; color: #1e3a5f; }}
  .metric .lbl {{ font-size: 0.75rem; color: #64748b; text-transform: uppercase; }}
  img {{ max-width: 100%; height: auto; border-radius: 8px; margin: 0.5rem 0; }}
  .meta {{ font-size: 0.875rem; color: #64748b; margin-top: 2rem; }}
  @media print {{ body {{ max-width: 100%; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <h1>House Price Prediction Report</h1>
  <p class="meta">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

  <h2>Input Features</h2>
  <table>
    <tr><th>Feature</th><th>Value</th></tr>
'''
    for k, v in data.items():
        html += f'    <tr><td>{k}</td><td>{v}</td></tr>\n'

    html += f'''  </table>

  <h2>Predicted Sale Price</h2>
  <div class="price">${price:,.2f} USD</div>

  <h2>Model Metrics (Test Set)</h2>
  <div class="metrics">
'''
    m = metrics_data.get('test', {})
    for lbl, key in [('MSE', 'MSE'), ('RMSE', 'RMSE'), ('MAE', 'MAE'), ('R²', 'R2'), ('MAPE', 'MAPE'), ('Accuracy', 'Accuracy')]:
        val = m.get(key, 0)
        if key in ['R2', 'MAPE', 'Accuracy']:
            val = f'{float(val):.2%}' if key == 'R2' else f'{float(val):.2f}%'
        else:
            val = f'${float(val):,.0f}'
        html += f'    <div class="metric"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>\n'

    html += '''  </div>

  <h2>Model Plots</h2>
'''
    plots_dir = os.path.join('static', 'plots')
    for name in ['ml_pipeline_plots.png', 'actual_vs_predicted.png']:
        p = os.path.join(plots_dir, name)
        if os.path.exists(p):
            html += f'  <p><strong>{name.replace(".png", "").replace("_", " ").title()}</strong></p>\n'
            html += f'  <img src="/static/plots/{name}" alt="{name}" style="max-width:100%;" />\n'

    html += f'''
  <p class="meta">Algorithm: Gradient Descent with Feature Engineering | Ames Housing Dataset</p>
  <p class="meta no-print"><br><strong>To download as PDF:</strong> Press Ctrl+P (or Cmd+P) → Choose "Save as PDF" → Save</p>
</body>
</html>'''

    return Response(html, mimetype='text/html')


@app.route('/api/report/pdf')
def report_pdf():
    """Generate and download PDF report."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
        from reportlab.lib.enums import TA_CENTER
        from datetime import datetime
    except ImportError:
        return jsonify({'error': 'reportlab not installed. pip install reportlab'}), 500

    data = request.args.to_dict()
    if not data:
        return jsonify({'error': 'No input. Submit a prediction first.'}), 400

    data = _parse_input(data)
    from inference import DEFAULT_INPUT
    for k, v in DEFAULT_INPUT.items():
        if k not in data or data[k] is None or data[k] == '':
            data[k] = v

    try:
        from inference import predict_price
        model, preprocessor = get_model()
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        price = predict_price(data, model, preprocessor)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    metrics_path = os.path.join('saved_models', 'metrics.json')
    metrics_data = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=0.75*inch, leftMargin=0.75*inch)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph('House Price Prediction Report', styles['Title']))
    story.append(Paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', styles['Normal']))
    story.append(Spacer(1, 0.3*inch))

    story.append(Paragraph('Input Features', styles['Heading2']))
    table_data = [['Feature', 'Value']] + [[k, str(v)] for k, v in data.items()]
    t = Table(table_data)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e3a5f')),
                          ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                          ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                          ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                          ('FONTSIZE', (0, 0), (-1, 0), 12),
                          ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                          ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                          ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)]))
    story.append(t)
    story.append(Spacer(1, 0.3*inch))

    story.append(Paragraph('Predicted Sale Price', styles['Heading2']))
    story.append(Paragraph(f'<b>${price:,.2f} USD</b>', ParagraphStyle('price', parent=styles['Normal'], fontSize=18, textColor=colors.HexColor('#1e3a5f'))))
    story.append(Spacer(1, 0.3*inch))

    m = metrics_data.get('test', {})
    story.append(Paragraph('Model Metrics (Test Set)', styles['Heading2']))
    metrics_data_table = [['Metric', 'Value']]
    for k in ['MSE', 'RMSE', 'MAE', 'R2', 'MAPE', 'Accuracy']:
        v = m.get(k, 0)
        if k in ['R2', 'MAPE', 'Accuracy']:
            v = f'{float(v):.2%}' if k == 'R2' else f'{float(v):.2f}%'
        else:
            v = f'${float(v):,.0f}'
        metrics_data_table.append([k, v])
    t2 = Table(metrics_data_table)
    t2.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.5, colors.grey)]))
    story.append(t2)

    plots_dir = os.path.join('static', 'plots')
    for name in ['ml_pipeline_plots.png', 'actual_vs_predicted.png']:
        p = os.path.join(plots_dir, name)
        if os.path.exists(p):
            story.append(PageBreak())
            story.append(Paragraph(name.replace('.png', '').replace('_', ' ').title(), styles['Heading2']))
            story.append(Image(p, width=5*inch, height=3*inch))

    doc.build(story)
    buffer.seek(0)
    return send_file(buffer, mimetype='application/pdf', as_attachment=True, download_name='house_price_report.pdf')


if __name__ == '__main__':
    app.run(debug=True, port=5000)
