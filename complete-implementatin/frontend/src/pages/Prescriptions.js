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
  IconButton,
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
} from '@mui/material';
import {
  Add as AddIcon,
  Edit as EditIcon,
  Delete as DeleteIcon,
  CheckCircle as CheckIcon,
} from '@mui/icons-material';
import { DatePicker } from '@mui/x-date-pickers/DatePicker';
import { LocalizationProvider } from '@mui/x-date-pickers/LocalizationProvider';
import { AdapterDateFns } from '@mui/x-date-pickers/AdapterDateFns';
import apiService from '../services/apiService';

function Prescriptions() {
  const [prescriptions, setPrescriptions] = useState([]);
  const [patients, setPatients] = useState([]);
  const [medications, setMedications] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [openDialog, setOpenDialog] = useState(false);
  const [editingPrescription, setEditingPrescription] = useState(null);
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'success' });

  // Form state
  const [formData, setFormData] = useState({
    patient_id: '',
    medication_id: '',
    dosage: '',
    frequency: '',
    duration: '',
    quantity: '',
    prescribed_by: '',
    prescription_date: new Date(),
    notes: '',
  });

  useEffect(() => {
    fetchData();
  }, []);

  const fetchData = async () => {
    try {
      setLoading(true);
      const [prescriptionsData, patientsData, medicationsData] = await Promise.all([
        apiService.getPrescriptions(),
        apiService.getPatients(),
        apiService.getMedications(),
      ]);

      setPrescriptions(prescriptionsData);
      setPatients(patientsData);
      setMedications(medicationsData);
    } catch (err) {
      setError('Failed to load data');
      console.error('Error fetching data:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleInputChange = (field, value) => {
    setFormData(prev => ({
      ...prev,
      [field]: value,
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    try {
      if (editingPrescription) {
        await apiService.updatePrescription(editingPrescription.prescription_id, formData);
        setSnackbar({ open: true, message: 'Prescription updated successfully', severity: 'success' });
      } else {
        await apiService.createPrescription(formData);
        setSnackbar({ open: true, message: 'Prescription created successfully', severity: 'success' });
      }

      setOpenDialog(false);
      setEditingPrescription(null);
      resetForm();
      fetchData();
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to save prescription', severity: 'error' });
      console.error('Error saving prescription:', err);
    }
  };

  const handleEdit = (prescription) => {
    setEditingPrescription(prescription);
    setFormData({
      patient_id: prescription.patient_id,
      medication_id: prescription.medication_id,
      dosage: prescription.dosage,
      frequency: prescription.frequency,
      duration: prescription.duration,
      quantity: prescription.quantity,
      prescribed_by: prescription.prescribed_by,
      prescription_date: new Date(prescription.prescription_date),
      notes: prescription.notes || '',
    });
    setOpenDialog(true);
  };

  const handleDelete = async (prescriptionId) => {
    if (window.confirm('Are you sure you want to delete this prescription?')) {
      try {
        await apiService.deletePrescription(prescriptionId);
        setSnackbar({ open: true, message: 'Prescription deleted successfully', severity: 'success' });
        fetchData();
      } catch (err) {
        setSnackbar({ open: true, message: 'Failed to delete prescription', severity: 'error' });
        console.error('Error deleting prescription:', err);
      }
    }
  };

  const handleVerify = async (prescription) => {
    try {
      const verification = await apiService.verifyPrescription({
        prescription_id: prescription.prescription_id,
        patient_id: prescription.patient_id,
        medication_id: prescription.medication_id,
        dosage: prescription.dosage,
        frequency: prescription.frequency,
        duration: prescription.duration,
        quantity: prescription.quantity,
      });

      const message = verification.verification_status === 'passed'
        ? 'Prescription verification passed'
        : 'Prescription verification failed - check warnings';

      setSnackbar({
        open: true,
        message,
        severity: verification.verification_status === 'passed' ? 'success' : 'warning'
      });
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to verify prescription', severity: 'error' });
      console.error('Error verifying prescription:', err);
    }
  };

  const resetForm = () => {
    setFormData({
      patient_id: '',
      medication_id: '',
      dosage: '',
      frequency: '',
      duration: '',
      quantity: '',
      prescribed_by: '',
      prescription_date: new Date(),
      notes: '',
    });
  };

  const getStatusColor = (status) => {
    switch (status) {
      case 'active':
        return 'success';
      case 'cancelled':
        return 'error';
      case 'completed':
        return 'info';
      default:
        return 'default';
    }
  };

  const getPatientName = (patientId) => {
    const patient = patients.find(p => p.patient_id === patientId);
    return patient ? `${patient.first_name} ${patient.last_name}` : patientId;
  };

  const getMedicationName = (medicationId) => {
    const medication = medications.find(m => m.medication_id === medicationId);
    return medication ? medication.name : medicationId;
  };

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <Typography variant="h6">Loading prescriptions...</Typography>
      </Box>
    );
  }

  return (
    <LocalizationProvider dateAdapter={AdapterDateFns}>
      <Box>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
          <Typography variant="h4">Prescriptions</Typography>
          <Button
            variant="contained"
            startIcon={<AddIcon />}
            onClick={() => {
              resetForm();
              setEditingPrescription(null);
              setOpenDialog(true);
            }}
          >
            New Prescription
          </Button>
        </Box>

        {error && (
          <Alert severity="error" sx={{ mb: 2 }}>
            {error}
          </Alert>
        )}

        <Card>
          <CardContent>
            <TableContainer component={Paper}>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Prescription ID</TableCell>
                    <TableCell>Patient</TableCell>
                    <TableCell>Medication</TableCell>
                    <TableCell>Dosage</TableCell>
                    <TableCell>Frequency</TableCell>
                    <TableCell>Duration</TableCell>
                    <TableCell>Quantity</TableCell>
                    <TableCell>Status</TableCell>
                    <TableCell>Date</TableCell>
                    <TableCell>Actions</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {prescriptions.map((prescription) => (
                    <TableRow key={prescription.prescription_id}>
                      <TableCell>{prescription.prescription_id}</TableCell>
                      <TableCell>{getPatientName(prescription.patient_id)}</TableCell>
                      <TableCell>{getMedicationName(prescription.medication_id)}</TableCell>
                      <TableCell>{prescription.dosage}</TableCell>
                      <TableCell>{prescription.frequency}</TableCell>
                      <TableCell>{prescription.duration}</TableCell>
                      <TableCell>{prescription.quantity}</TableCell>
                      <TableCell>
                        <Chip
                          label={prescription.status}
                          color={getStatusColor(prescription.status)}
                          size="small"
                        />
                      </TableCell>
                      <TableCell>
                        {new Date(prescription.prescription_date).toLocaleDateString()}
                      </TableCell>
                      <TableCell>
                        <IconButton
                          size="small"
                          onClick={() => handleVerify(prescription)}
                          title="Verify"
                        >
                          <CheckIcon />
                        </IconButton>
                        <IconButton
                          size="small"
                          onClick={() => handleEdit(prescription)}
                          title="Edit"
                        >
                          <EditIcon />
                        </IconButton>
                        <IconButton
                          size="small"
                          onClick={() => handleDelete(prescription.prescription_id)}
                          title="Delete"
                        >
                          <DeleteIcon />
                        </IconButton>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          </CardContent>
        </Card>

        {/* Add/Edit Dialog */}
        <Dialog open={openDialog} onClose={() => setOpenDialog(false)} maxWidth="md" fullWidth>
          <DialogTitle>
            {editingPrescription ? 'Edit Prescription' : 'New Prescription'}
          </DialogTitle>
          <form onSubmit={handleSubmit}>
            <DialogContent>
              <Grid container spacing={2} sx={{ mt: 1 }}>
                <Grid item xs={12} sm={6}>
                  <FormControl fullWidth>
                    <InputLabel>Patient</InputLabel>
                    <Select
                      value={formData.patient_id}
                      onChange={(e) => handleInputChange('patient_id', e.target.value)}
                      label="Patient"
                    >
                      {patients.map((patient) => (
                        <MenuItem key={patient.patient_id} value={patient.patient_id}>
                          {patient.first_name} {patient.last_name}
                        </MenuItem>
                      ))}
                    </Select>
                  </FormControl>
                </Grid>

                <Grid item xs={12} sm={6}>
                  <FormControl fullWidth>
                    <InputLabel>Medication</InputLabel>
                    <Select
                      value={formData.medication_id}
                      onChange={(e) => handleInputChange('medication_id', e.target.value)}
                      label="Medication"
                    >
                      {medications.map((medication) => (
                        <MenuItem key={medication.medication_id} value={medication.medication_id}>
                          {medication.name} ({medication.drug_class})
                        </MenuItem>
                      ))}
                    </Select>
                  </FormControl>
                </Grid>

                <Grid item xs={12} sm={6}>
                  <TextField
                    fullWidth
                    label="Dosage"
                    value={formData.dosage}
                    onChange={(e) => handleInputChange('dosage', e.target.value)}
                    placeholder="e.g., 1 tablet"
                  />
                </Grid>

                <Grid item xs={12} sm={6}>
                  <TextField
                    fullWidth
                    label="Frequency"
                    value={formData.frequency}
                    onChange={(e) => handleInputChange('frequency', e.target.value)}
                    placeholder="e.g., Twice daily"
                  />
                </Grid>

                <Grid item xs={12} sm={6}>
                  <TextField
                    fullWidth
                    label="Duration"
                    value={formData.duration}
                    onChange={(e) => handleInputChange('duration', e.target.value)}
                    placeholder="e.g., 30 days"
                  />
                </Grid>

                <Grid item xs={12} sm={6}>
                  <TextField
                    fullWidth
                    label="Quantity"
                    type="number"
                    value={formData.quantity}
                    onChange={(e) => handleInputChange('quantity', e.target.value)}
                  />
                </Grid>

                <Grid item xs={12} sm={6}>
                  <TextField
                    fullWidth
                    label="Prescribed By"
                    value={formData.prescribed_by}
                    onChange={(e) => handleInputChange('prescribed_by', e.target.value)}
                    placeholder="e.g., Dr. Smith"
                  />
                </Grid>

                <Grid item xs={12} sm={6}>
                  <DatePicker
                    label="Prescription Date"
                    value={formData.prescription_date}
                    onChange={(date) => handleInputChange('prescription_date', date)}
                    renderInput={(params) => <TextField {...params} fullWidth />}
                  />
                </Grid>

                <Grid item xs={12}>
                  <TextField
                    fullWidth
                    label="Notes"
                    multiline
                    rows={3}
                    value={formData.notes}
                    onChange={(e) => handleInputChange('notes', e.target.value)}
                    placeholder="Additional notes or instructions"
                  />
                </Grid>
              </Grid>
            </DialogContent>
            <DialogActions>
              <Button onClick={() => setOpenDialog(false)}>Cancel</Button>
              <Button type="submit" variant="contained">
                {editingPrescription ? 'Update' : 'Create'}
              </Button>
            </DialogActions>
          </form>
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
    </LocalizationProvider>
  );
}

export default Prescriptions;
