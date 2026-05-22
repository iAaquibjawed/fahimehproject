import React, { useState, useEffect, useCallback } from 'react';
import {
  Box,
  Typography,
  Card,
  CardContent,
  Grid,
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
  Alert,
  Snackbar,
  LinearProgress,
} from '@mui/material';
import {
  Add as AddIcon,
  Edit as EditIcon,
  Warning as WarningIcon,
  TrendingUp as TrendingUpIcon,
} from '@mui/icons-material';
import { Bar, Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import apiService from '../services/apiService';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend
);

function Inventory() {
  const [inventory, setInventory] = useState([]);
  const [lowStockAlerts, setLowStockAlerts] = useState([]);
  const [expiryAlerts, setExpiryAlerts] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'success' });
  const [showLowStockOnly, setShowLowStockOnly] = useState(false);

  const fetchInventoryData = useCallback(async () => {
    try {
      setLoading(true);
      const [inventoryData, lowStockData, expiryData, analyticsData] = await Promise.all([
        apiService.getInventory({ low_stock_only: showLowStockOnly }),
        apiService.getLowStockAlerts(),
        apiService.getExpiryAlerts(),
        apiService.getInventoryAnalytics(),
      ]);

      setInventory(inventoryData.data);
      setLowStockAlerts(lowStockData.data);
      setExpiryAlerts(expiryData.data);
      setAnalytics(analyticsData.data);
    } catch (err) {
      setError('Failed to load inventory data');
      console.error('Error fetching inventory data:', err);
    } finally {
      setLoading(false);
    }
  }, [showLowStockOnly]);

  useEffect(() => {
    fetchInventoryData();
  }, [fetchInventoryData]);

  const handleRestock = async (medicationId, quantity) => {
    try {
      await apiService.restockMedication(medicationId, quantity);
      setSnackbar({ open: true, message: 'Medication restocked successfully', severity: 'success' });
      fetchInventoryData();
    } catch (err) {
      setSnackbar({ open: true, message: 'Failed to restock medication', severity: 'error' });
      console.error('Error restocking medication:', err);
    }
  };

  const getStockStatusColor = (status) => {
    switch (status) {
      case 'Low':
        return 'error';
      case 'Adequate':
        return 'success';
      default:
        return 'default';
    }
  };

  const getUrgencyColor = (urgency) => {
    switch (urgency) {
      case 'Critical':
        return 'error';
      case 'High':
        return 'warning';
      case 'Medium':
        return 'info';
      default:
        return 'default';
    }
  };

  // Chart data
  const stockLevelsData = {
    labels: inventory.slice(0, 10).map(item => item.medication_name),
    datasets: [
      {
        label: 'Current Stock',
        data: inventory.slice(0, 10).map(item => item.current_stock),
        backgroundColor: 'rgba(54, 162, 235, 0.8)',
      },
      {
        label: 'Minimum Stock',
        data: inventory.slice(0, 10).map(item => item.minimum_stock),
        backgroundColor: 'rgba(255, 99, 132, 0.8)',
      },
    ],
  };

  const demandPredictionData = {
    labels: ['Week 1', 'Week 2', 'Week 3', 'Week 4'],
    datasets: [
      {
        label: 'Predicted Demand',
        data: [120, 135, 150, 145],
        borderColor: 'rgb(75, 192, 192)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
        tension: 0.1,
      },
    ],
  };

  if (loading) {
    return (
      <Box sx={{ width: '100%', mt: 2 }}>
        <LinearProgress />
        <Typography variant="h6" sx={{ mt: 2 }}>
          Loading inventory...
        </Typography>
      </Box>
    );
  }

  return (
    <Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
        <Typography variant="h4">Inventory Management</Typography>
        <Box>
          <Button
            variant={showLowStockOnly ? 'contained' : 'outlined'}
            onClick={() => setShowLowStockOnly(!showLowStockOnly)}
            startIcon={<WarningIcon />}
            sx={{ mr: 2 }}
          >
            {showLowStockOnly ? 'Show All' : 'Low Stock Only'}
          </Button>
          <Button
            variant="contained"
            startIcon={<AddIcon />}
            onClick={() => {/* TODO: Implement add inventory item */}}
          >
            Add Item
          </Button>
        </Box>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {/* Analytics Cards */}
      {analytics && (
        <Grid container spacing={3} sx={{ mb: 3 }}>
          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Total Medications
                </Typography>
                <Typography variant="h4">
                  {analytics.total_medications}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Low Stock Items
                </Typography>
                <Typography variant="h4" color="warning.main">
                  {analytics.low_stock_count}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Out of Stock
                </Typography>
                <Typography variant="h4" color="error.main">
                  {analytics.out_of_stock_count}
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} sm={6} md={3}>
            <Card>
              <CardContent>
                <Typography color="textSecondary" gutterBottom>
                  Total Value
                </Typography>
                <Typography variant="h4">
                  ${analytics.total_inventory_value}
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      )}

      {/* Alerts */}
      {(lowStockAlerts.length > 0 || expiryAlerts.length > 0) && (
        <Grid container spacing={3} sx={{ mb: 3 }}>
          {lowStockAlerts.length > 0 && (
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom color="warning.main">
                    Low Stock Alerts
                  </Typography>
                  {lowStockAlerts.slice(0, 5).map((alert, index) => (
                    <Alert
                      key={index}
                      severity={getUrgencyColor(alert.urgency_level)}
                      sx={{ mb: 1 }}
                    >
                      <Typography variant="subtitle2">
                        {alert.medication_name}
                      </Typography>
                      <Typography variant="body2">
                        {alert.current_stock} units remaining
                        {alert.days_until_stockout && ` (${alert.days_until_stockout} days)`}
                      </Typography>
                    </Alert>
                  ))}
                </CardContent>
              </Card>
            </Grid>
          )}

          {expiryAlerts.length > 0 && (
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom color="error.main">
                    Expiry Alerts
                  </Typography>
                  {expiryAlerts.slice(0, 5).map((alert, index) => (
                    <Alert
                      key={index}
                      severity={getUrgencyColor(alert.urgency_level)}
                      sx={{ mb: 1 }}
                    >
                      <Typography variant="subtitle2">
                        {alert.medication_name}
                      </Typography>
                      <Typography variant="body2">
                        Expires: {new Date(alert.expiry_date).toLocaleDateString()}
                        ({alert.days_until_expiry} days)
                      </Typography>
                    </Alert>
                  ))}
                </CardContent>
              </Card>
            </Grid>
          )}
        </Grid>
      )}

      {/* Charts */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Stock Levels
              </Typography>
              <Box sx={{ height: 300 }}>
                <Bar data={stockLevelsData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Demand Prediction
              </Typography>
              <Box sx={{ height: 300 }}>
                <Line data={demandPredictionData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Inventory Table */}
      <Card>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Inventory Items
          </Typography>
          <TableContainer component={Paper}>
            <Table>
              <TableHead>
                <TableRow>
                  <TableCell>Medication</TableCell>
                  <TableCell>Drug Class</TableCell>
                  <TableCell>Current Stock</TableCell>
                  <TableCell>Min Stock</TableCell>
                  <TableCell>Max Stock</TableCell>
                  <TableCell>Status</TableCell>
                  <TableCell>Unit Cost</TableCell>
                  <TableCell>Supplier</TableCell>
                  <TableCell>Last Restocked</TableCell>
                  <TableCell>Actions</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {inventory.map((item) => (
                  <TableRow key={item.medication_id}>
                    <TableCell>{item.medication_name}</TableCell>
                    <TableCell>{item.drug_class}</TableCell>
                    <TableCell>{item.current_stock}</TableCell>
                    <TableCell>{item.minimum_stock}</TableCell>
                    <TableCell>{item.maximum_stock}</TableCell>
                    <TableCell>
                      <Chip
                        label={item.stock_status}
                        color={getStockStatusColor(item.stock_status)}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>${item.unit_cost || 'N/A'}</TableCell>
                    <TableCell>{item.supplier || 'N/A'}</TableCell>
                    <TableCell>
                      {item.last_restocked ? new Date(item.last_restocked).toLocaleDateString() : 'N/A'}
                    </TableCell>
                    <TableCell>
                      <IconButton
                        size="small"
                        onClick={() => handleRestock(item.medication_id, 50)}
                        title="Restock"
                      >
                        <TrendingUpIcon />
                      </IconButton>
                      <IconButton
                        size="small"
                        onClick={() => {/* TODO: Implement edit */}}
                        title="Edit"
                      >
                        <EditIcon />
                      </IconButton>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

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

export default Inventory;
