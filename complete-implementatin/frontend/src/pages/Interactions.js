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
  Warning as WarningIcon,
} from '@mui/icons-material';
import apiService from '../services/apiService';

function Interactions() {
  const [interactions, setInteractions] = useState([]);
  const [highRiskCombinations, setHighRiskCombinations] = useState([]);
  const [severityStats, setSeverityStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'success' });
  const [openCheckDialog, setOpenCheckDialog] = useState(false);
  const [checkResult, setCheckResult] = useState(null);

  // Form state for interaction check
  const [checkData, setCheckData] = useState({
    medication_1: '',
    medication_2: '',
    drug_class_1: '',
    drug_class_2: '',
    dosage_form_1: 'Tablet',
    dosage_form_2: 'Tablet',
    strength_1: 1.0,
    strength_2: 1.0,
    frequency_1: 1,
    frequency_2: 1,
  });

  useEffect(() => {
    fetchData();
  }, []);

  const fetchData = async () => {
    try {
      setLoading(true);
      const [interactionsData, highRiskData, statsData] = await Promise.all([
        apiService.getInteractionDatabase(),
        apiService.getHighRiskCombinations(),
        apiService.getSeverityStatistics(),
      ]);

      setInteractions(interactionsData.data);
      setHighRiskCombinations(highRiskData.data);
      setSeverityStats(statsData.data);
    } catch (err) {
      setError('Failed to load interaction data');
      console.error('Error fetching interaction data:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleCheckInteraction = async () => {
    try {
      const result = await apiService.checkDrugInteraction(checkData);
      setCheckResult(result.data);
      setSnackbar({ open: true, message: 'Interaction check completed', severity: 'success' });
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to check interaction', severity: 'error' });
      console.error('Error checking interaction:', err);
    }
  };

  const getSeverityColor = (severity) => {
    switch (severity) {
      case 'Severe':
        return 'error';
      case 'Moderate':
        return 'warning';
      case 'Mild':
        return 'info';
      default:
        return 'default';
    }
  };


  if (loading) {
    return (
      <Box sx={{ width: '100%', mt: 2 }}>
        <LinearProgress />
        <Typography variant="h6" sx={{ mt: 2 }}>
          Loading interactions...
        </Typography>
      </Box>
    );
  }

  return (
    <Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
        <Typography variant="h4">Drug Interactions</Typography>
        <Button
          variant="contained"
          startIcon={<WarningIcon />}
          onClick={() => setOpenCheckDialog(true)}
        >
          Check Interaction
        </Button>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {/* Statistics Cards */}
      {severityStats && (
        <Grid container spacing={3} sx={{ mb: 3 }}>
          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Total Interactions
                </Typography>
                <Typography variant="h4">
                  {severityStats.total_interactions}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  High Severity
                </Typography>
                <Typography variant="h4" color="error.main">
                  {severityStats.summary?.high_severity_count || 0}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Moderate Severity
                </Typography>
                <Typography variant="h4" color="warning.main">
                  {severityStats.summary?.moderate_severity_count || 0}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Mild Severity
                </Typography>
                <Typography variant="h4" color="info.main">
                  {severityStats.summary?.mild_severity_count || 0}
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      )}

      {/* High Risk Combinations */}
      {highRiskCombinations.length > 0 && (
        <Card sx={{ mb: 3 }}>
          <CardContent>
            <Typography variant="h6" gutterBottom color="error.main">
              High-Risk Drug Combinations
            </Typography>
            <TableContainer component={Paper}>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Medication 1</TableCell>
                    <TableCell>Medication 2</TableCell>
                    <TableCell>Interaction Type</TableCell>
                    <TableCell>Description</TableCell>
                    <TableCell>Clinical Effects</TableCell>
                    <TableCell>Management</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {highRiskCombinations.map((combo, index) => (
                    <TableRow key={index}>
                      <TableCell>{combo.medication_1}</TableCell>
                      <TableCell>{combo.medication_2}</TableCell>
                      <TableCell>{combo.interaction_type}</TableCell>
                      <TableCell>{combo.description}</TableCell>
                      <TableCell>{combo.clinical_effects}</TableCell>
                      <TableCell>{combo.management}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          </CardContent>
        </Card>
      )}

      {/* Interaction Check Results */}
      {checkResult && (
        <Card sx={{ mb: 3 }}>
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Interaction Check Results
            </Typography>

            <Grid container spacing={2}>
              <Grid item xs={12} sm={6}>
                <Typography variant="subtitle1">
                  <strong>Medications:</strong> {checkResult.medication_1} + {checkResult.medication_2}
                </Typography>
              </Grid>

              <Grid item xs={12} sm={6}>
                <Typography variant="subtitle1">
                  <strong>Severity:</strong>
                  <Chip
                    label={checkResult.interaction_severity}
                    color={getSeverityColor(checkResult.interaction_severity)}
                    sx={{ ml: 1 }}
                  />
                </Typography>
              </Grid>

              <Grid item xs={12}>
                <Typography variant="subtitle1">
                  <strong>Description:</strong> {checkResult.description}
                </Typography>
              </Grid>

              <Grid item xs={12}>
                <Typography variant="subtitle1">
                  <strong>Clinical Effects:</strong> {checkResult.clinical_effects}
                </Typography>
              </Grid>

              <Grid item xs={12}>
                <Typography variant="subtitle1">
                  <strong>Management:</strong> {checkResult.management}
                </Typography>
              </Grid>

              <Grid item xs={12}>
                <Typography variant="subtitle1">
                  <strong>Recommendation:</strong> {checkResult.recommendation}
                </Typography>
              </Grid>

              <Grid item xs={12}>
                <Typography variant="subtitle1">
                  <strong>Probability:</strong> {(checkResult.probability * 100).toFixed(1)}%
                </Typography>
              </Grid>
            </Grid>
          </CardContent>
        </Card>
      )}

      {/* All Interactions */}
      <Card>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            All Drug Interactions
          </Typography>
          <TableContainer component={Paper}>
            <Table>
              <TableHead>
                <TableRow>
                  <TableCell>Medication 1</TableCell>
                  <TableCell>Medication 2</TableCell>
                  <TableCell>Type</TableCell>
                  <TableCell>Severity</TableCell>
                  <TableCell>Description</TableCell>
                  <TableCell>Clinical Effects</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {interactions.map((interaction, index) => (
                  <TableRow key={index}>
                    <TableCell>{interaction.medication_1}</TableCell>
                    <TableCell>{interaction.medication_2}</TableCell>
                    <TableCell>{interaction.interaction_type}</TableCell>
                    <TableCell>
                      <Chip
                        label={interaction.severity}
                        color={getSeverityColor(interaction.severity)}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>{interaction.description}</TableCell>
                    <TableCell>{interaction.clinical_effects}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

      {/* Interaction Check Dialog */}
      <Dialog open={openCheckDialog} onClose={() => setOpenCheckDialog(false)} maxWidth="md" fullWidth>
        <DialogTitle>Check Drug Interaction</DialogTitle>
        <DialogContent>
          <Grid container spacing={2} sx={{ mt: 1 }}>
            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Medication 1"
                value={checkData.medication_1}
                onChange={(e) => setCheckData(prev => ({ ...prev, medication_1: e.target.value }))}
                placeholder="e.g., Aspirin"
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Medication 2"
                value={checkData.medication_2}
                onChange={(e) => setCheckData(prev => ({ ...prev, medication_2: e.target.value }))}
                placeholder="e.g., Warfarin"
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Drug Class 1"
                value={checkData.drug_class_1}
                onChange={(e) => setCheckData(prev => ({ ...prev, drug_class_1: e.target.value }))}
                placeholder="e.g., NSAID"
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Drug Class 2"
                value={checkData.drug_class_2}
                onChange={(e) => setCheckData(prev => ({ ...prev, drug_class_2: e.target.value }))}
                placeholder="e.g., Anticoagulant"
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <FormControl fullWidth>
                <InputLabel>Dosage Form 1</InputLabel>
                <Select
                  value={checkData.dosage_form_1}
                  onChange={(e) => setCheckData(prev => ({ ...prev, dosage_form_1: e.target.value }))}
                  label="Dosage Form 1"
                >
                  <MenuItem value="Tablet">Tablet</MenuItem>
                  <MenuItem value="Capsule">Capsule</MenuItem>
                  <MenuItem value="Injection">Injection</MenuItem>
                  <MenuItem value="Inhaler">Inhaler</MenuItem>
                  <MenuItem value="Cream">Cream</MenuItem>
                </Select>
              </FormControl>
            </Grid>

            <Grid item xs={12} sm={6}>
              <FormControl fullWidth>
                <InputLabel>Dosage Form 2</InputLabel>
                <Select
                  value={checkData.dosage_form_2}
                  onChange={(e) => setCheckData(prev => ({ ...prev, dosage_form_2: e.target.value }))}
                  label="Dosage Form 2"
                >
                  <MenuItem value="Tablet">Tablet</MenuItem>
                  <MenuItem value="Capsule">Capsule</MenuItem>
                  <MenuItem value="Injection">Injection</MenuItem>
                  <MenuItem value="Inhaler">Inhaler</MenuItem>
                  <MenuItem value="Cream">Cream</MenuItem>
                </Select>
              </FormControl>
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Strength 1"
                type="number"
                value={checkData.strength_1}
                onChange={(e) => setCheckData(prev => ({ ...prev, strength_1: parseFloat(e.target.value) }))}
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Strength 2"
                type="number"
                value={checkData.strength_2}
                onChange={(e) => setCheckData(prev => ({ ...prev, strength_2: parseFloat(e.target.value) }))}
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Frequency 1 (per day)"
                type="number"
                value={checkData.frequency_1}
                onChange={(e) => setCheckData(prev => ({ ...prev, frequency_1: parseInt(e.target.value) }))}
              />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField
                fullWidth
                label="Frequency 2 (per day)"
                type="number"
                value={checkData.frequency_2}
                onChange={(e) => setCheckData(prev => ({ ...prev, frequency_2: parseInt(e.target.value) }))}
              />
            </Grid>
          </Grid>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpenCheckDialog(false)}>Cancel</Button>
          <Button variant="contained" onClick={handleCheckInteraction}>
            Check Interaction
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

export default Interactions;
