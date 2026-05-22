import React, { useState, useEffect } from 'react';
import {
  Box,
  Typography,
  Card,
  CardContent,
  Grid,
  TextField,
  Button,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Alert,
  Snackbar,
  LinearProgress,
} from '@mui/material';
import {
  Psychology as PsychologyIcon,
} from '@mui/icons-material';
import apiService from '../services/apiService';

function Predictions() {
  const [diseasePatterns, setDiseasePatterns] = useState([]);
  const [healthInsights, setHealthInsights] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'success' });
  const [openPredictionDialog, setOpenPredictionDialog] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);

  // Form state for disease prediction
  const [patientInfo, setPatientInfo] = useState({
    age: '',
    gender: '',
    symptoms: [],
    medical_history: [],
    smoking_status: 'Non-smoker',
    bmi: '',
    season: 'Spring',
  });

  const [symptomInput, setSymptomInput] = useState('');
  const [historyInput, setHistoryInput] = useState('');

  useEffect(() => {
    fetchData();
  }, []);

  const fetchData = async () => {
    try {
      setLoading(true);
      const [patternsData, insightsData] = await Promise.all([
        apiService.getDiseasePatterns(),
        apiService.getHealthInsights(),
      ]);

      setDiseasePatterns(patternsData.data);
      setHealthInsights(insightsData.data);
    } catch (err) {
      setError('Failed to load prediction data');
      console.error('Error fetching prediction data:', err);
    } finally {
      setLoading(false);
    }
  };

  const handlePredictDiseases = async () => {
    try {
      const result = await apiService.predictDiseases(patientInfo);
      setPredictionResult(result.data);
      setSnackbar({ open: true, message: 'Disease prediction completed', severity: 'success' });
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to predict diseases', severity: 'error' });
      console.error('Error predicting diseases:', err);
    }
  };

  const handleAnalyzeSymptoms = async () => {
    try {
      const symptoms = symptomInput.split(',').map(s => s.trim()).filter(s => s);
      if (symptoms.length === 0) {
        setSnackbar({ open: true, message: 'Please enter at least one symptom', severity: 'warning' });
        return;
      }

      const result = await apiService.analyzeSymptoms(symptoms);
      setPredictionResult(result.data);
      setSnackbar({ open: true, message: 'Symptom analysis completed', severity: 'success' });
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to analyze symptoms', severity: 'error' });
      console.error('Error analyzing symptoms:', err);
    }
  };

  const addSymptom = () => {
    if (symptomInput.trim()) {
      setPatientInfo(prev => ({
        ...prev,
        symptoms: [...prev.symptoms, symptomInput.trim()],
      }));
      setSymptomInput('');
    }
  };

  const removeSymptom = (index) => {
    setPatientInfo(prev => ({
      ...prev,
      symptoms: prev.symptoms.filter((_, i) => i !== index),
    }));
  };

  const addHistory = () => {
    if (historyInput.trim()) {
      setPatientInfo(prev => ({
        ...prev,
        medical_history: [...prev.medical_history, historyInput.trim()],
      }));
      setHistoryInput('');
    }
  };

  const removeHistory = (index) => {
    setPatientInfo(prev => ({
      ...prev,
      medical_history: prev.medical_history.filter((_, i) => i !== index),
    }));
  };

  const resetForm = () => {
    setPatientInfo({
      age: '',
      gender: '',
      symptoms: [],
      medical_history: [],
      smoking_status: 'Non-smoker',
      bmi: '',
      season: 'Spring',
    });
    setSymptomInput('');
    setHistoryInput('');
    setPredictionResult(null);
  };

  if (loading) {
    return (
      <Box sx={{ width: '100%', mt: 2 }}>
        <LinearProgress />
        <Typography variant="h6" sx={{ mt: 2 }}>
          Loading predictions...
        </Typography>
      </Box>
    );
  }

  return (
    <Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
        <Typography variant="h4">Disease Predictions & Analysis</Typography>
        <Button
          variant="contained"
          startIcon={<PsychologyIcon />}
          onClick={() => setOpenPredictionDialog(true)}
        >
          Predict Diseases
        </Button>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {/* Health Insights */}
      {healthInsights && (
        <Grid container spacing={3} sx={{ mb: 3 }}>
          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Most Prescribed Class
                </Typography>
                <Typography variant="h6">
                  {healthInsights.insights?.most_prescribed_class || 'N/A'}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Most Common Disease
                </Typography>
                <Typography variant="h6">
                  {healthInsights.insights?.most_common_disease || 'N/A'}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Total Patients
                </Typography>
                <Typography variant="h6">
                  {healthInsights.insights?.total_patients || 0}
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      )}

      {/* Symptom Analysis */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Quick Symptom Analysis
          </Typography>
          <Box sx={{ display: 'flex', gap: 2, mb: 2 }}>
            <TextField
              fullWidth
              label="Enter symptoms (comma-separated)"
              value={symptomInput}
              onChange={(e) => setSymptomInput(e.target.value)}
              placeholder="e.g., fever, headache, cough"
            />
            <Button
              variant="contained"
              onClick={handleAnalyzeSymptoms}
              sx={{ minWidth: 120 }}
            >
              Analyze
            </Button>
          </Box>
        </CardContent>
      </Card>

      {/* Disease Patterns */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Common Disease Patterns
          </Typography>
          <TableContainer component={Paper}>
            <Table>
              <TableHead>
                <TableRow>
                  <TableCell>Disease</TableCell>
                  <TableCell>Age Group</TableCell>
                  <TableCell>Gender</TableCell>
                  <TableCell>Seasonal Pattern</TableCell>
                  <TableCell>Prevalence Score</TableCell>
                  <TableCell>Common Medications</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {diseasePatterns.map((pattern, index) => (
                  <TableRow key={index}>
                    <TableCell>{pattern.disease_name}</TableCell>
                    <TableCell>{pattern.age_group}</TableCell>
                    <TableCell>{pattern.gender_preference}</TableCell>
                    <TableCell>{pattern.seasonal_pattern}</TableCell>
                    <TableCell>
                      <Chip
                        label={`${(pattern.prevalence_score * 100).toFixed(1)}%`}
                        color={pattern.prevalence_score > 0.7 ? 'success' : pattern.prevalence_score > 0.5 ? 'warning' : 'default'}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>
                      {pattern.common_medications?.slice(0, 2).join(', ') || 'N/A'}
                      {pattern.common_medications?.length > 2 && '...'}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

      {/* Prediction Results */}
      {predictionResult && (
        <Card>
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Prediction Results
            </Typography>

            {predictionResult.predicted_diseases && (
              <Box sx={{ mb: 2 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Predicted Diseases:
                </Typography>
                {predictionResult.predicted_diseases.map((disease, index) => (
                  <Chip
                    key={index}
                    label={disease}
                    color="primary"
                    sx={{ mr: 1, mb: 1 }}
                  />
                ))}
              </Box>
            )}

            {predictionResult.matching_diseases && (
              <Box sx={{ mb: 2 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Matching Diseases:
                </Typography>
                {predictionResult.matching_diseases.slice(0, 5).map((disease, index) => (
                  <Box key={index} sx={{ mb: 1 }}>
                    <Typography variant="body2">
                      <strong>{disease.disease_name}</strong> -
                      Match Score: {(disease.match_score * 100).toFixed(1)}%
                    </Typography>
                    <Typography variant="caption" color="textSecondary">
                      Matching symptoms: {disease.matching_symptoms.join(', ')}
                    </Typography>
                  </Box>
                ))}
              </Box>
            )}

            {predictionResult.medication_recommendations && (
              <Box sx={{ mb: 2 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Medication Recommendations:
                </Typography>
                {Object.entries(predictionResult.medication_recommendations).map(([disease, medications]) => (
                  <Box key={disease} sx={{ mb: 1 }}>
                    <Typography variant="body2" fontWeight="bold">
                      {disease}:
                    </Typography>
                    <Typography variant="body2">
                      {medications.join(', ')}
                    </Typography>
                  </Box>
                ))}
              </Box>
            )}

            {predictionResult.risk_factors && (
              <Box sx={{ mb: 2 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Risk Factors:
                </Typography>
                {predictionResult.risk_factors.map((factor, index) => (
                  <Chip
                    key={index}
                    label={factor}
                    color="warning"
                    size="small"
                    sx={{ mr: 1, mb: 1 }}
                  />
                ))}
              </Box>
            )}

            {predictionResult.prevention_suggestions && (
              <Box>
                <Typography variant="subtitle1" gutterBottom>
                  Prevention Suggestions:
                </Typography>
                {predictionResult.prevention_suggestions.map((suggestion, index) => (
                  <Typography key={index} variant="body2" sx={{ mb: 0.5 }}>
                    • {suggestion}
                  </Typography>
                ))}
              </Box>
            )}
          </CardContent>
        </Card>
      )}

      {/* Disease Prediction Dialog */}
      <Dialog open={openPredictionDialog} onClose={() => setOpenPredictionDialog(false)} maxWidth="md" fullWidth>
        <DialogTitle>Disease Prediction</DialogTitle>
        <DialogContent>
          <Grid container spacing={2} sx={{ mt: 1 }}>
            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Age"
                type="number"
                value={patientInfo.age}
                onChange={(e) => setPatientInfo(prev => ({ ...prev, age: e.target.value }))}
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <FormControl fullWidth>
                <InputLabel>Gender</InputLabel>
                <Select
                  value={patientInfo.gender}
                  onChange={(e) => setPatientInfo(prev => ({ ...prev, gender: e.target.value }))}
                  label="Gender"
                >
                  <MenuItem value="Male">Male</MenuItem>
                  <MenuItem value="Female">Female</MenuItem>
                  <MenuItem value="Other">Other</MenuItem>
                </Select>
              </FormControl>
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="BMI"
                type="number"
                value={patientInfo.bmi}
                onChange={(e) => setPatientInfo(prev => ({ ...prev, bmi: e.target.value }))}
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <FormControl fullWidth>
                <InputLabel>Season</InputLabel>
                <Select
                  value={patientInfo.season}
                  onChange={(e) => setPatientInfo(prev => ({ ...prev, season: e.target.value }))}
                  label="Season"
                >
                  <MenuItem value="Spring">Spring</MenuItem>
                  <MenuItem value="Summer">Summer</MenuItem>
                  <MenuItem value="Fall">Fall</MenuItem>
                  <MenuItem value="Winter">Winter</MenuItem>
                </Select>
              </FormControl>
            </Grid>

            <Grid item xs={12}>
              <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
                <TextField
                  fullWidth
                  label="Add Symptom"
                  value={symptomInput}
                  onChange={(e) => setSymptomInput(e.target.value)}
                  onKeyPress={(e) => e.key === 'Enter' && addSymptom()}
                />
                <Button variant="outlined" onClick={addSymptom}>
                  Add
                </Button>
              </Box>
              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
                {patientInfo.symptoms.map((symptom, index) => (
                  <Chip
                    key={index}
                    label={symptom}
                    onDelete={() => removeSymptom(index)}
                    color="primary"
                  />
                ))}
              </Box>
            </Grid>

            <Grid item xs={12}>
              <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
                <TextField
                  fullWidth
                  label="Add Medical History"
                  value={historyInput}
                  onChange={(e) => setHistoryInput(e.target.value)}
                  onKeyPress={(e) => e.key === 'Enter' && addHistory()}
                />
                <Button variant="outlined" onClick={addHistory}>
                  Add
                </Button>
              </Box>
              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
                {patientInfo.medical_history.map((history, index) => (
                  <Chip
                    key={index}
                    label={history}
                    onDelete={() => removeHistory(index)}
                    color="secondary"
                  />
                ))}
              </Box>
            </Grid>
          </Grid>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpenPredictionDialog(false)}>Cancel</Button>
          <Button onClick={resetForm}>Reset</Button>
          <Button variant="contained" onClick={handlePredictDiseases}>
            Predict
          </Button>
        </DialogActions>
      </Dialog>

      <Snackbar
        open={snackbar.open}
        autoHideDuration={6000}
        onClose={() => setSnackbar({ ...snackbar, open: false })}
      >
        <Alert
          onClose={() => setSnackbar({ ...snackbar, open: false })}
          severity={snackbar.severity}
        >
          {snackbar.message}
        </Alert>
      </Snackbar>
    </Box>
  );
}

export default Predictions;
