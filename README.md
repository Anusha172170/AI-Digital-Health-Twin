# 🧬 AI-Based Digital Health Twin for Predictive Healthcare

> **Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)**  
> **Vasireddy Venkatadri Institute of Technology (VVIT)**  
> **Major Project | Batch ID: AIML-C-13**

---

## 📌 Abstract

Healthcare systems across the world primarily follow a reactive approach, where diseases are diagnosed and treated only after noticeable symptoms appear. Although wearable devices and Internet of Medical Things (IoMT) sensors continuously collect physiological parameters such as heart rate, blood pressure, oxygen saturation ($SpO_2$), glucose levels, sleep quality, and physical activity, most existing healthcare applications merely display raw health data or provide simple threshold-based alerts. These systems lack intelligent prediction, personalized simulation, long-term health modeling, and preventive recommendations. As a result, patients, especially those suffering from chronic diseases, elderly individuals, and people living in remote areas, often experience delayed diagnosis and increased healthcare costs.

To address these research gaps, this project proposes an **AI-Based Digital Health Twin for Predictive Healthcare Using IoMT and Machine Learning**. The proposed system creates a personalized virtual replica (Digital Twin) of every patient's health by continuously collecting physiological data from IoMT devices such as smartwatches, pulse oximeters, ECG sensors, glucometers, and blood pressure monitors. Advanced machine learning algorithms including XGBoost and Scikit-learn analyze both historical and real-time health data to predict potential risks related to cardiovascular diseases, diabetes, hypertension, kidney disorders, sleep abnormalities, and stress.

The proposed implementation utilizes **Flutter** for mobile application development, **Python with FastAPI** for backend services, **MongoDB Atlas** for cloud database management, **Firebase Authentication** and **Cloud Messaging** for secure communication and notifications, and AI/ML libraries such as Scikit-learn, XGBoost, Pandas, and NumPy for predictive analytics. Through an extensive literature survey of recent Digital Twin, Artificial Intelligence, IoMT, and predictive healthcare research published between 2023 and 2026, this work aims to develop an intelligent preventive healthcare platform capable of improving early disease detection, reducing unnecessary hospital visits, supporting continuous remote patient monitoring, and promoting personalized healthcare through predictive simulation and data-driven clinical decision support.

---




## 📁 Project Structure

The project is organized into the following modules:

```text
AI-Digital-Health-Twin/
│
├── Architecture/          # System architecture and design
├── Documentation/         # Project documentation
├── docs/validation/       # Validation documents
├── lib/                   # Application source code
├── ml_engine/              # Machine learning components
├── tests/                  # Testing and validation
├── wearable_integration/  # Wearable and IoMT integration
│
├── .gitignore
└── README.md
```

Each module is organized to support the development of the AI-Based Digital Health Twin system.

## 🏗️ Proposed System Architecture & Data Flow

The AI Digital Health Twin system follows a wearable-to-cloud architecture to collect health parameters, process the data, and generate AI-based health risk predictions.

### System Workflow

1. **Health Data Collection:** Wearable sensors collect health parameters such as heart rate, SpO₂, body temperature and other supported measurements.
2. **ESP32 Processing:** The ESP32 microcontroller receives sensor readings and prepares the data for transmission.
3. **Data Transmission:** Data is transmitted to the mobile application using Bluetooth or Wi-Fi.
4. **Mobile Application:** The Flutter application displays the collected health information.
5. **Backend Processing:** FastAPI receives the data, validates it and prepares it for further processing.
6. **Database Storage:** MongoDB stores health readings and relevant prediction records.
7. **Machine Learning:** The XGBoost model analyses the available health features and estimates potential health risks.
8. **Explainable AI:** SHAP helps explain which input features influenced the model prediction.
9. **Final Output:** The mobile application displays health readings and AI-based risk assessment.

### Architecture Diagram

```mermaid
flowchart TD
    A[Wearable Health Sensors] --> B[ESP32 Microcontroller]
    B --> C[Bluetooth / Wi-Fi]
    C --> D[Flutter Mobile Application]
    D --> E[FastAPI Backend]
    E --> F[Data Preprocessing]
    F --> G[MongoDB Database]
    F --> H[XGBoost ML Model]
    H --> I[SHAP Explainable AI]
    I --> J[Health Risk Assessment]
    J --> K[Mobile Dashboard]
```

**Note:** This represents the proposed architecture. Actual implementation and sensor integration will be validated during development.


## 📅 Detailed Plan of Action (Project Roadmap)

To ensure systematic completion of the project, the workflow is divided into 5 structured phases across the academic timeline:

```mermaid
gantt
    title Project Implementation Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1: Planning & Design
    Review 0 & Architecture Setup  :done, p1, 2026-08-15, 2026-09-05
    Dataset Selection & Preprocessing :active, p2, 2026-09-06, 2026-09-20
    section Phase 2: ML Pipeline
    XGBoost & Scikit-Learn Model Training :p3, 2026-09-21, 2026-10-15
    SHAP Explainable AI Integration       :p4, 2026-10-16, 2026-10-30
    section Phase 3: Backend & DB
    FastAPI Development & MongoDB Integration :p5, 2026-10-31, 2026-11-20
    Firebase Auth & Push Notifications      :p6, 2026-11-21, 2026-12-05
    section Phase 4: Frontend & Hardware
    Flutter App UI & Trajectory Simulator  :p7, 2026-12-06, 2027-01-10
    ESP32 / IoMT Vitals Sensor Ingestion   :p8, 2027-01-11, 2027-01-25
    section Phase 5: Testing & Paper
    End-to-End Testing & Paper Draft       :p9, 2027-01-26, 2027-02-28
"# ayaan" 
