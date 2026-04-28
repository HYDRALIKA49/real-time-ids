from scapy.all import sniff, IP, TCP, UDP
import numpy as np
import pandas as pd
import pickle

# Load pre-trained scaler and label encoder
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

def packet_to_features(pkt):
    # Simplified feature extraction (you'd map to 41 NSL-KDD features)
    features = [0]*41
    if IP in pkt:
        features[0] = 1  # duration placeholder
        features[4] = len(pkt[IP])  # src_bytes
        features[5] = 0  # dst_bytes
    return np.array(features).reshape(1, -1)

def predict_packet(pkt, model):
    features = packet_to_features(pkt)
    features_scaled = scaler.transform(features)
    features_scaled = features_scaled.reshape(features_scaled.shape[0], features_scaled.shape[1], 1)
    pred = model.predict(features_scaled, verbose=0)
    return "ANOMALY" if pred[0][0] > 0.5 else "NORMAL"

def start_sniffing(model):
    print("Listening for packets...")
    sniff(prn=lambda pkt: print(f"{pkt.summary()} -> {predict_packet(pkt, model)}"), store=0)