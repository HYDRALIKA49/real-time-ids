from flask import Flask, render_template, request, jsonify, send_file
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import joblib
import os
from datetime import datetime
import json
import pandas as pd
from collections import defaultdict
import threading
import time

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
model = None
scaler = None
feature_columns = None
detection_history = []
alerts = []
model_metadata = {}
settings = {
    'alert_threshold': 0.5,
    'realtime_monitoring': True,
    'notification_enabled': True
}
stats_lock = threading.Lock()

def load_model_and_metadata():
    """Load model and all metadata"""
    global model, scaler, feature_columns, model_metadata
    
    try:
        if os.path.exists('models/ids_model.h5'):
            model = tf.keras.models.load_model('models/ids_model.h5')
            scaler = joblib.load('models/scaler.pkl')
            feature_columns = joblib.load('models/feature_columns.pkl')
            
            if os.path.exists('models/model_metadata.json'):
                with open('models/model_metadata.json', 'r') as f:
                    model_metadata = json.load(f)
            
            print("✓ Model and metadata loaded successfully")
            return True
        else:
            print("❌ Model not found. Run train_enhanced.py first!")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Routes
@app.route('/')
def index():
    """Main dashboard"""
    return render_template('dashboard.html')

@app.route('/reports')
def reports():
    """Reports page"""
    return render_template('reports.html')

@app.route('/settings')
def settings_page():
    """Settings page"""
    return render_template('settings.html')

@app.route('/api/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'model_loaded': model is not None,
        'model_accuracy': model_metadata.get('accuracy', 0),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/settings', methods=['GET', 'POST'])
def manage_settings():
    """Get or update settings"""
    global settings
    
    if request.method == 'GET':
        return jsonify(settings)
    else:
        data = request.json
        settings.update(data)
        return jsonify({'message': 'Settings updated', 'settings': settings})

@app.route('/api/predict', methods=['POST'])
def predict():
    """Enhanced prediction endpoint"""
    global model, scaler
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.json
        features = np.array(data['features'])
        
        if len(features) != 41:
            return jsonify({'error': f'Expected 41 features, got {len(features)}'}), 400
        
        # Scale and predict
        features_scaled = scaler.transform(features.reshape(1, -1))
        prediction = model.predict(features_scaled, verbose=0)
        confidence = float(prediction[0][0])
        
        # Apply threshold from settings
        is_anomaly = confidence > settings.get('alert_threshold', 0.5)
        
        # Determine threat level
        if confidence > 0.8:
            threat_level = "CRITICAL"
        elif confidence > 0.6:
            threat_level = "HIGH"
        elif confidence > 0.5:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"
        
        result = {
            'anomaly': is_anomaly,
            'confidence': confidence,
            'confidence_percent': f"{confidence*100:.1f}%",
            'threat_level': threat_level if is_anomaly else "NONE",
            'timestamp': datetime.now().isoformat(),
            'features_used': len(features)
        }
        
        # Store with thread safety
        with stats_lock:
            detection_history.insert(0, result)
            if len(detection_history) > 1000:
                detection_history.pop()
            
            if is_anomaly:
                alerts.insert(0, result)
                if len(alerts) > 200:
                    alerts.pop()
                
                # Emit real-time alert
                socketio.emit('new_alert', result)
                print(f"🚨 {threat_level} ALERT: Anomaly detected with {confidence*100:.1f}% confidence")
        
        # Emit detection
        socketio.emit('new_detection', result)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history')
def get_history():
    """Get detection history with filters"""
    limit = request.args.get('limit', default=100, type=int)
    anomaly_only = request.args.get('anomaly_only', default=False, type=bool)
    
    with stats_lock:
        if anomaly_only:
            history = [d for d in detection_history if d['anomaly']]
        else:
            history = detection_history
        
        return jsonify({
            'history': history[:limit],
            'alerts': alerts[:50],
            'total': len(detection_history),
            'alerts_count': len(alerts)
        })

@app.route('/api/stats')
def get_stats():
    """Get enhanced statistics"""
    with stats_lock:
        if not detection_history:
            return jsonify({
                'total': 0,
                'anomalies': 0,
                'normal': 0,
                'anomaly_rate': 0,
                'avg_confidence': 0,
                'threat_levels': {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0},
                'timeframe': 'all'
            })
        
        anomalies = sum(1 for d in detection_history if d['anomaly'])
        avg_confidence = np.mean([d['confidence'] for d in detection_history])
        
        # Count threat levels
        threat_counts = defaultdict(int)
        for d in detection_history:
            if d['anomaly']:
                threat_counts[d['threat_level']] += 1
        
        # Calculate trend
        recent = detection_history[:10]
        previous = detection_history[10:20]
        recent_rate = sum(1 for d in recent if d['anomaly']) / len(recent) if recent else 0
        previous_rate = sum(1 for d in previous if d['anomaly']) / len(previous) if previous else 0
        trend = "increasing" if recent_rate > previous_rate else "decreasing" if recent_rate < previous_rate else "stable"
        
        return jsonify({
            'total': len(detection_history),
            'anomalies': anomalies,
            'normal': len(detection_history) - anomalies,
            'anomaly_rate': (anomalies / len(detection_history)) * 100 if detection_history else 0,
            'avg_confidence': avg_confidence * 100,
            'threat_levels': dict(threat_counts),
            'trend': trend,
            'recent_rate': recent_rate * 100,
            'timeframe': 'last_1000_packets'
        })

@app.route('/api/reset', methods=['POST'])
def reset():
    """Reset all history"""
    global detection_history, alerts
    with stats_lock:
        detection_history = []
        alerts = []
    socketio.emit('history_reset', {'message': 'History has been reset'})
    return jsonify({'message': 'History reset successfully'})

@app.route('/api/export', methods=['GET'])
def export_data():
    """Export detection data as CSV"""
    with stats_lock:
        df = pd.DataFrame(detection_history)
        if df.empty:
            return jsonify({'error': 'No data to export'}), 404
        
        # Add readable columns
        if not df.empty:
            df['timestamp_readable'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        csv_path = f'export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        df.to_csv(csv_path, index=False)
        
        return send_file(csv_path, as_attachment=True)

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f"Client connected: {request.sid}")
    emit('connected', {'status': 'connected', 'timestamp': datetime.now().isoformat()})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f"Client disconnected: {request.sid}")

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🛡️ ADVANCED REAL-TIME INTRUSION DETECTION SYSTEM")
    print("="*70)
    
    if load_model_and_metadata():
        print("\n✅ System ready with enhanced features!")
        print(f"📊 Model accuracy: {model_metadata.get('accuracy', 0)*100:.1f}%")
        print("\n📍 Access the dashboard: http://127.0.0.1:5000")
        print("📱 Pages:")
        print("   • Dashboard: http://127.0.0.1:5000")
        print("   • Reports: http://127.0.0.1:5000/reports")
        print("   • Settings: http://127.0.0.1:5000/settings")
        print("\n⚠️ Press Ctrl+C to stop the server")
        print("="*70 + "\n")
        
        socketio.run(app, debug=False, host='127.0.0.1', port=5000)
    else:
        print("\n❌ Failed to load model!")
        print("Please run: python train_enhanced.py")
        input("\nPress Enter to exit...")