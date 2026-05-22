import React, { useState, useEffect } from 'react';
import {
  Grid,
  Card,
  CardContent,
  Typography,
  Box,
  LinearProgress,
  Alert,
  Button,
} from '@mui/material';
import {
  TrendingUp,
  TrendingDown,
  Warning,
  CheckCircle,
  Inventory,
  Medication,
} from '@mui/icons-material';
import { Line, Bar } from 'react-chartjs-2';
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

function Dashboard() {
  const [stats, setStats] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchDashboardData();
  }, []);

  const fetchDashboardData = async () => {
    try {
      setLoading(true);
      const [statsData, inventoryAlerts, interactionAlerts, healthInsights] = await Promise.all([
        apiService.getSystemStats(),
        apiService.getLowStockAlerts(),
        apiService.getHighRiskCombinations(),
        apiService.getHealthInsights(),
      ]);

      setStats(statsData.data);

      // Combine alerts
      const allAlerts = [
        ...inventoryAlerts.data.map(alert => ({
          type: 'inventory',
          severity: alert.urgency_level,
          message: `${alert.medication_name}: ${alert.alert_type}`,
          details: `${alert.current_stock} units remaining`,
        })),
        ...interactionAlerts.data.high_risk_combinations.slice(0, 3).map(combo => ({
          type: 'interaction',
          severity: 'high',
          message: `High-risk combination: ${combo.medication_1} + ${combo.medication_2}`,
          details: combo.description,
        })),
      ];

      setAlerts(allAlerts);
    } catch (err) {
      setError('Failed to load dashboard data');
      console.error('Dashboard error:', err);
    } finally {
      setLoading(false);
    }
  };

  const getAlertColor = (severity) => {
    switch (severity) {
      case 'Critical':
      case 'high':
        return 'error';
      case 'High':
      case 'medium':
        return 'warning';
      default:
        return 'info';
    }
  };

  const getAlertIcon = (type) => {
    switch (type) {
      case 'inventory':
        return <Inventory />;
      case 'interaction':
        return <Warning />;
      default:
        return <CheckCircle />;
    }
  };

  if (loading) {
    return (
      <Box sx={{ width: '100%', mt: 2 }}>
        <LinearProgress />
        <Typography variant="h6" sx={{ mt: 2 }}>
          Loading dashboard...
        </Typography>
      </Box>
    );
  }

  if (error) {
    return (
      <Alert severity="error" sx={{ mb: 2 }}>
        {error}
        <Button onClick={fetchDashboardData} sx={{ ml: 2 }}>
          Retry
        </Button>
      </Alert>
    );
  }

  // Sample chart data
  const prescriptionTrendData = {
    labels: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'],
    datasets: [
      {
        label: 'Prescriptions',
        data: [120, 135, 150, 145, 160, 175],
        borderColor: 'rgb(75, 192, 192)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
        tension: 0.1,
      },
    ],
  };

  const inventoryData = {
    labels: ['Aspirin', 'Metformin', 'Lisinopril', 'Atorvastatin', 'Omeprazole'],
    datasets: [
      {
        label: 'Current Stock',
        data: [150, 200, 180, 120, 90],
        backgroundColor: [
          'rgba(255, 99, 132, 0.8)',
          'rgba(54, 162, 235, 0.8)',
          'rgba(255, 205, 86, 0.8)',
          'rgba(75, 192, 192, 0.8)',
          'rgba(153, 102, 255, 0.8)',
        ],
      },
    ],
  };

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Pharmacy Dashboard
      </Typography>

      {/* Stats Cards */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
                <Medication color="primary" sx={{ mr: 1 }} />
                <Typography color="textSecondary" gutterBottom>
                  Total Medications
                </Typography>
              </Box>
              <Typography variant="h4">
                {stats?.total_medications || 0}
              </Typography>
              <Box sx={{ display: 'flex', alignItems: 'center', mt: 1 }}>
                <TrendingUp color="success" sx={{ mr: 0.5, fontSize: 16 }} />
                <Typography variant="body2" color="success.main">
                  +5% from last month
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
                <Warning color="warning" sx={{ mr: 1 }} />
                <Typography color="textSecondary" gutterBottom>
                  Low Stock Items
                </Typography>
              </Box>
              <Typography variant="h4" color="warning.main">
                {stats?.low_stock_count || 0}
              </Typography>
              <Box sx={{ display: 'flex', alignItems: 'center', mt: 1 }}>
                <TrendingDown color="error" sx={{ mr: 0.5, fontSize: 16 }} />
                <Typography variant="body2" color="error.main">
                  {stats?.low_stock_count > 0 ? 'Action required' : 'All good'}
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
                <Inventory color="info" sx={{ mr: 1 }} />
                <Typography color="textSecondary" gutterBottom>
                  Inventory Value
                </Typography>
              </Box>
              <Typography variant="h4">
                ${stats?.total_inventory_value || 0}
              </Typography>
              <Box sx={{ display: 'flex', alignItems: 'center', mt: 1 }}>
                <TrendingUp color="success" sx={{ mr: 0.5, fontSize: 16 }} />
                <Typography variant="body2" color="success.main">
                  +2% from last month
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
                <CheckCircle color="success" sx={{ mr: 1 }} />
                <Typography color="textSecondary" gutterBottom>
                  Stock Health
                </Typography>
              </Box>
              <Typography variant="h4" color="success.main">
                {stats?.stock_health_percentage || 0}%
              </Typography>
              <LinearProgress
                variant="determinate"
                value={stats?.stock_health_percentage || 0}
                sx={{ mt: 1 }}
              />
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Alerts */}
      {alerts.length > 0 && (
        <Card sx={{ mb: 3 }}>
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Recent Alerts
            </Typography>
            {alerts.map((alert, index) => (
              <Alert
                key={index}
                severity={getAlertColor(alert.severity)}
                icon={getAlertIcon(alert.type)}
                sx={{ mb: 1 }}
              >
                <Typography variant="subtitle2">{alert.message}</Typography>
                <Typography variant="body2">{alert.details}</Typography>
              </Alert>
            ))}
          </CardContent>
        </Card>
      )}

      {/* Charts */}
      <Grid container spacing={3}>
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Prescription Trends
              </Typography>
              <Box sx={{ height: 300 }}>
                <Line data={prescriptionTrendData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Top Medications Stock
              </Typography>
              <Box sx={{ height: 300 }}>
                <Bar data={inventoryData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Model Performance */}
      {stats?.model_performance && (
        <Card sx={{ mt: 3 }}>
          <CardContent>
            <Typography variant="h6" gutterBottom>
              ML Model Performance
            </Typography>
            <Grid container spacing={2}>
              <Grid item xs={12} sm={4}>
                <Box sx={{ textAlign: 'center' }}>
                  <Typography variant="h4" color="primary">
                    {(stats.model_performance.drug_interaction_accuracy * 100).toFixed(1)}%
                  </Typography>
                  <Typography variant="body2" color="textSecondary">
                    Drug Interaction Accuracy
                  </Typography>
                </Box>
              </Grid>
              <Grid item xs={12} sm={4}>
                <Box sx={{ textAlign: 'center' }}>
                  <Typography variant="h4" color="success.main">
                    {(stats.model_performance.disease_prediction_accuracy * 100).toFixed(1)}%
                  </Typography>
                  <Typography variant="body2" color="textSecondary">
                    Disease Prediction Accuracy
                  </Typography>
                </Box>
              </Grid>
              <Grid item xs={12} sm={4}>
                <Box sx={{ textAlign: 'center' }}>
                  <Typography variant="h4" color="info.main">
                    {(stats.model_performance.medication_demand_r2 * 100).toFixed(1)}%
                  </Typography>
                  <Typography variant="body2" color="textSecondary">
                    Demand Prediction R²
                  </Typography>
                </Box>
              </Grid>
            </Grid>
          </CardContent>
        </Card>
      )}

      {/* System Status */}
      <Card sx={{ mt: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            System Status
          </Typography>
          <Grid container spacing={2}>
            <Grid item xs={12} sm={6} md={3}>
              <Box sx={{ display: 'flex', alignItems: 'center' }}>
                <CheckCircle color="success" sx={{ mr: 1 }} />
                <Box>
                  <Typography variant="body2" color="textSecondary">
                    System Uptime
                  </Typography>
                  <Typography variant="h6">
                    {stats?.system_uptime || '24h 15m'}
                  </Typography>
                </Box>
              </Box>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Box sx={{ display: 'flex', alignItems: 'center' }}>
                <TrendingUp color="primary" sx={{ mr: 1 }} />
                <Box>
                  <Typography variant="body2" color="textSecondary">
                    Predictions Made
                  </Typography>
                  <Typography variant="h6">
                    {stats?.predictions_made || 320}
                  </Typography>
                </Box>
              </Box>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Box sx={{ display: 'flex', alignItems: 'center' }}>
                <Warning color="warning" sx={{ mr: 1 }} />
                <Box>
                  <Typography variant="body2" color="textSecondary">
                    Interactions Checked
                  </Typography>
                  <Typography variant="h6">
                    {stats?.interactions_checked || 450}
                  </Typography>
                </Box>
              </Box>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Box sx={{ display: 'flex', alignItems: 'center' }}>
                <Medication color="info" sx={{ mr: 1 }} />
                <Box>
                  <Typography variant="body2" color="textSecondary">
                    Total Prescriptions
                  </Typography>
                  <Typography variant="h6">
                    {stats?.total_prescriptions || 1250}
                  </Typography>
                </Box>
              </Box>
            </Grid>
          </Grid>
        </CardContent>
      </Card>

      {/* Quick Actions */}
      <Card sx={{ mt: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Quick Actions
          </Typography>
          <Grid container spacing={2}>
            <Grid item xs={12} sm={6} md={3}>
              <Button
                variant="contained"
                fullWidth
                startIcon={<Medication />}
                href="/prescriptions"
              >
                New Prescription
              </Button>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Button
                variant="outlined"
                fullWidth
                startIcon={<Inventory />}
                href="/inventory"
              >
                Check Inventory
              </Button>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Button
                variant="outlined"
                fullWidth
                startIcon={<Warning />}
                href="/interactions"
              >
                Check Interactions
              </Button>
            </Grid>
            <Grid item xs={12} sm={6} md={3}>
              <Button
                variant="outlined"
                fullWidth
                startIcon={<TrendingUp />}
                href="/predictions"
              >
                View Predictions
              </Button>
            </Grid>
          </Grid>
        </CardContent>
      </Card>
    </Box>
  );
}

export default Dashboard;
