import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor
api.interceptors.request.use(
  (config) => {
    // Add auth token if available
    const token = localStorage.getItem('token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Response interceptor
api.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    if (error.response?.status === 401) {
      // Handle unauthorized access
      localStorage.removeItem('token');
      window.location.href = '/login';
    }
    return Promise.reject(error);
  }
);

const apiService = {
  // System endpoints
  getSystemStats: () => api.get('/api/stats'),
  getHealth: () => api.get('/health'),

  // Prescription endpoints
  getPrescriptions: (params = {}) => api.get('/api/prescriptions', { params }),
  getPrescription: (id) => api.get(`/api/prescriptions/${id}`),
  createPrescription: (data) => api.post('/api/prescriptions', data),
  updatePrescription: (id, data) => api.put(`/api/prescriptions/${id}`, data),
  deletePrescription: (id) => api.delete(`/api/prescriptions/${id}`),
  verifyPrescription: (data) => api.post('/api/prescriptions/verify', data),
  getPatientPrescriptionHistory: (patientId, limit = 50) =>
    api.get(`/api/prescriptions/patient/${patientId}/history`, { params: { limit } }),

  // Inventory endpoints
  getInventory: (params = {}) => api.get('/api/inventory', { params }),
  getInventoryItem: (medicationId) => api.get(`/api/inventory/${medicationId}`),
  createInventoryItem: (data) => api.post('/api/inventory', data),
  updateInventoryItem: (medicationId, data) => api.put(`/api/inventory/${medicationId}`, data),
  getLowStockAlerts: () => api.get('/api/inventory/alerts/low-stock'),
  getExpiryAlerts: (daysAhead = 30) => api.get('/api/inventory/alerts/expiry', { params: { days_ahead: daysAhead } }),
  predictMedicationDemand: (medicationIds, daysAhead = 7) =>
    api.post('/api/inventory/predict-demand', { medication_ids: medicationIds, days_ahead: daysAhead }),
  restockMedication: (medicationId, quantity, batchNumber = null, expiryDate = null) =>
    api.post(`/api/inventory/restock/${medicationId}`, { quantity, batch_number: batchNumber, expiry_date: expiryDate }),
  getInventoryAnalytics: () => api.get('/api/inventory/analytics/summary'),

  // Prediction endpoints
  predictDiseases: (patientInfo) => api.post('/api/predictions/disease-prediction', { patient_info: patientInfo }),
  getMedicationRecommendations: (diseaseName) => api.get(`/api/predictions/medication-recommendations/${diseaseName}`),
  getDiseasePatterns: (params = {}) => api.get('/api/predictions/disease-patterns', { params }),
  analyzeSymptoms: (symptoms) => api.post('/api/predictions/symptom-analysis', { symptoms }),
  getHealthInsights: () => api.get('/api/predictions/health-insights'),
  assessPatientRisk: (patientId) => api.get(`/api/predictions/risk-assessment/${patientId}`),

  // Interaction endpoints
  checkDrugInteraction: (interactionData) => api.post('/api/interactions/check', interactionData),
  checkPatientInteractions: (patientId, newMedicationId) =>
    api.post('/api/interactions/check-patient', { patient_id: patientId, new_medication_id: newMedicationId }),
  checkBulkInteractions: (medications) => api.post('/api/interactions/check-bulk', { medications }),
  getInteractionDatabase: (params = {}) => api.get('/api/interactions/database', { params }),
  addInteraction: (data) => api.post('/api/interactions/add-interaction', data),
  getSeverityStatistics: () => api.get('/api/interactions/severity-stats'),
  getHighRiskCombinations: (limit = 20) => api.get('/api/interactions/high-risk-combinations', { params: { limit } }),

  // Patient endpoints (mock data for now)
  getPatients: () => Promise.resolve({
    data: [
      { patient_id: 'PAT001', first_name: 'John', last_name: 'Doe', date_of_birth: '1980-05-15', gender: 'Male' },
      { patient_id: 'PAT002', first_name: 'Jane', last_name: 'Smith', date_of_birth: '1975-08-22', gender: 'Female' },
      { patient_id: 'PAT003', first_name: 'Bob', last_name: 'Johnson', date_of_birth: '1990-12-03', gender: 'Male' },
      { patient_id: 'PAT004', first_name: 'Alice', last_name: 'Brown', date_of_birth: '1985-03-10', gender: 'Female' },
      { patient_id: 'PAT005', first_name: 'Charlie', last_name: 'Wilson', date_of_birth: '1970-11-25', gender: 'Male' },
    ]
  }),

  // Medication endpoints (mock data for now)
  getMedications: () => Promise.resolve({
    data: [
      { medication_id: 'MED001', name: 'Aspirin', drug_class: 'NSAID', dosage_form: 'Tablet', strength: '100mg' },
      { medication_id: 'MED002', name: 'Metformin', drug_class: 'Antidiabetic', dosage_form: 'Tablet', strength: '500mg' },
      { medication_id: 'MED003', name: 'Lisinopril', drug_class: 'ACE Inhibitor', dosage_form: 'Tablet', strength: '10mg' },
      { medication_id: 'MED004', name: 'Atorvastatin', drug_class: 'Statin', dosage_form: 'Tablet', strength: '20mg' },
      { medication_id: 'MED005', name: 'Omeprazole', drug_class: 'PPI', dosage_form: 'Capsule', strength: '20mg' },
      { medication_id: 'MED006', name: 'Albuterol', drug_class: 'Bronchodilator', dosage_form: 'Inhaler', strength: '90mcg' },
      { medication_id: 'MED007', name: 'Warfarin', drug_class: 'Anticoagulant', dosage_form: 'Tablet', strength: '5mg' },
      { medication_id: 'MED008', name: 'Insulin', drug_class: 'Antidiabetic', dosage_form: 'Injection', strength: '100 units/ml' },
      { medication_id: 'MED009', name: 'Prednisone', drug_class: 'Corticosteroid', dosage_form: 'Tablet', strength: '5mg' },
      { medication_id: 'MED010', name: 'Amoxicillin', drug_class: 'Antibiotic', dosage_form: 'Capsule', strength: '500mg' },
    ]
  }),
};

export default apiService;
