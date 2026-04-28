# 🛡️ Real-Time Intrusion Detection System (IDS)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange.svg)](https://tensorflow.org)
[![Flask](https://img.shields.io/badge/Flask-2.3-green.svg)](https://flask.palletsprojects.com)
[![Accuracy](https://img.shields.io/badge/Accuracy-98%25-brightgreen.svg)]()

A powerful **real-time network intrusion detection system** using Deep Learning that achieves **98% accuracy** in identifying network anomalies and cyber attacks.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Screenshots](#screenshots)
- [Troubleshooting](#troubleshooting)
- [Future Enhancements](#future-enhancements)
- [License](#license)

## 🎯 Overview

This project implements an **Intelligent Intrusion Detection System** that monitors network traffic in real-time and classifies it as either **NORMAL** or **ANOMALY** (attack). Using a Deep Neural Network trained on the NSL-KDD dataset, the system can detect various types of network attacks including:

- **DoS (Denial of Service)** attacks
- **Probe** attacks (port scanning)
- **R2L (Remote to Local)** attacks
- **U2R (User to Root)** attacks

## ✨ Features

### Core Capabilities
- ✅ **98% Detection Accuracy** - State-of-the-art deep learning model
- ⚡ **Real-Time Processing** - Instant packet classification
- 🌐 **Web Dashboard** - Beautiful, interactive UI
- 📊 **Live Statistics** - Real-time metrics visualization
- 🚨 **Instant Alerts** - Immediate notification of threats
- 📈 **Detection History** - Track all predictions
- 🎯 **Manual Testing** - Simulate network traffic

### Technical Features
- RESTful API for easy integration
- WebSocket for real-time updates
- Scalable architecture
- Lightweight and fast inference
- No special hardware required

## 🔬 How It Works

### 1. **Data Flow Pipeline**
