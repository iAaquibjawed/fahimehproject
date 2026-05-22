import React, { useState, useEffect } from 'react';
import {
  Box,
  Typography,
  Card,
  CardContent,
  Grid,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  LinearProgress,
  Alert,
} from '@mui/material';
import { Bar, Doughnut } from 'react-chartjs-2';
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
  ArcElement,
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
  Legend,
  ArcElement
);

function Analytics() {
  const [analytics, setAnalytics] = useState(null);
  const [healthInsights, setHealthInsights] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchAnalyticsData();
  }, []);

  const fetchAnalyticsData = async () => {
    try {
      setLoading(true);
      const [analyticsData, insightsData] = await Promise.all([
        apiService.getInventoryAnalytics(),
        apiService.getHealthInsights(),
      ]);

      setAnalytics(analyticsData.data);
      setHealthInsights(insightsData.data);
    } catch (err) {
      setError('Failed to load analytics data');
      console.error('Error fetching analytics data:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <Box sx={{ width: '100%', mt: 2 }}>
        <LinearProgress />
        <Typography variant="h6" sx={{ mt: 2 }}>
          Loading analytics...
        </Typography>
      </Box>
    );
  }

  if (error) {
    return (
      <Alert severity="error" sx={{ mb: 2 }}>
        {error}
      </Alert>
    );
  }

  // Chart data
  const prescriptionTrendsData = {
    labels: healthInsights?.prescription_trends?.map(trend => trend.drug_class) || [],
    datasets: [
      {
        label: 'Prescription Count',
        data: healthInsights?.prescription_trends?.map(trend => trend.count) || [],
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

  const diseasePrevalenceData = {
    labels: healthInsights?.common_diseases?.map(disease => disease.disease_name) || [],
    datasets: [
      {
        label: 'Prevalence Score',
        data: healthInsights?.common_diseases?.map(disease => disease.prevalence_score) || [],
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

  const ageDistributionData = {
    labels: healthInsights?.age_distribution?.map(age => age.age_group) || [],
    datasets: [
      {
        data: healthInsights?.age_distribution?.map(age => age.count) || [],
        backgroundColor: [
          'rgba(255, 99, 132, 0.8)',
          'rgba(54, 162, 235, 0.8)',
          'rgba(255, 205, 86, 0.8)',
          'rgba(75, 192, 192, 0.8)',
        ],
      },
    ],
  };

  const inventoryHealthData = {
    labels: ['Healthy Stock', 'Low Stock', 'Out of Stock'],
    datasets: [
      {
        data: [
          analytics?.total_medications - analytics?.low_stock_count - analytics?.out_of_stock_count || 0,
          analytics?.low_stock_count || 0,
          analytics?.out_of_stock_count || 0,
        ],
        backgroundColor: [
          'rgba(75, 192, 192, 0.8)',
          'rgba(255, 205, 86, 0.8)',
          'rgba(255, 99, 132, 0.8)',
        ],
      },
    ],
  };

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Analytics Dashboard
      </Typography>

      {/* Key Metrics */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Typography color="textSecondary" gutterBottom>
                Total Medications
              </Typography>
              <Typography variant="h4">
                {analytics?.total_medications || 0}
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Typography color="textSecondary" gutterBottom>
                Inventory Value
              </Typography>
              <Typography variant="h4">
                ${analytics?.total_inventory_value || 0}
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Typography color="textSecondary" gutterBottom>
                Stock Health
              </Typography>
              <Typography variant="h4" color="success.main">
                {analytics?.stock_health_percentage || 0}%
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Typography color="textSecondary" gutterBottom>
                Total Patients
              </Typography>
              <Typography variant="h4">
                {healthInsights?.insights?.total_patients || 0}
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Charts */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Prescription Trends by Drug Class
              </Typography>
              <Box sx={{ height: 300 }}>
                <Bar data={prescriptionTrendsData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Common Diseases Prevalence
              </Typography>
              <Box sx={{ height: 300 }}>
                <Bar data={diseasePrevalenceData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Patient Age Distribution
              </Typography>
              <Box sx={{ height: 300 }}>
                <Doughnut data={ageDistributionData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Inventory Health Status
              </Typography>
              <Box sx={{ height: 300 }}>
                <Doughnut data={inventoryHealthData} options={{ responsive: true, maintainAspectRatio: false }} />
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Detailed Tables */}
      <Grid container spacing={3}>
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Top Prescribed Drug Classes
              </Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Drug Class</TableCell>
                      <TableCell align="right">Count</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {healthInsights?.prescription_trends?.map((trend, index) => (
                      <TableRow key={index}>
                        <TableCell>{trend.drug_class}</TableCell>
                        <TableCell align="right">{trend.count}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Common Diseases
              </Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Disease</TableCell>
                      <TableCell align="right">Prevalence</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {healthInsights?.common_diseases?.map((disease, index) => (
                      <TableRow key={index}>
                        <TableCell>{disease.disease_name}</TableCell>
                        <TableCell align="right">
                          <Chip
                            label={`${(disease.prevalence_score * 100).toFixed(1)}%`}
                            color={disease.prevalence_score > 0.7 ? 'success' : disease.prevalence_score > 0.5 ? 'warning' : 'default'}
                            size="small"
                          />
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Age Group Distribution
              </Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Age Group</TableCell>
                      <TableCell align="right">Count</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {healthInsights?.age_distribution?.map((age, index) => (
                      <TableRow key={index}>
                        <TableCell>{age.age_group}</TableCell>
                        <TableCell align="right">{age.count}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Inventory Summary
              </Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Metric</TableCell>
                      <TableCell align="right">Value</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    <TableRow>
                      <TableCell>Total Medications</TableCell>
                      <TableCell align="right">{analytics?.total_medications || 0}</TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell>Low Stock Items</TableCell>
                      <TableCell align="right">{analytics?.low_stock_count || 0}</TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell>Out of Stock</TableCell>
                      <TableCell align="right">{analytics?.out_of_stock_count || 0}</TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell>Expiring Soon</TableCell>
                      <TableCell align="right">{analytics?.expiring_soon_count || 0}</TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell>Total Value</TableCell>
                      <TableCell align="right">${analytics?.total_inventory_value || 0}</TableCell>
                    </TableRow>
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Insights Summary */}
      <Card sx={{ mt: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Key Insights
          </Typography>
          <Grid container spacing={2}>
            <Grid item xs={12} md={6}>
              <Typography variant="body1" paragraph>
                <strong>Most Prescribed Class:</strong> {healthInsights?.insights?.most_prescribed_class || 'N/A'}
              </Typography>
              <Typography variant="body1" paragraph>
                <strong>Most Common Disease:</strong> {healthInsights?.insights?.most_common_disease || 'N/A'}
              </Typography>
            </Grid>
            <Grid item xs={12} md={6}>
              <Typography variant="body1" paragraph>
                <strong>Stock Health:</strong> {analytics?.stock_health_percentage || 0}% of medications are adequately stocked
              </Typography>
              <Typography variant="body1" paragraph>
                <strong>Inventory Value:</strong> Total inventory worth ${analytics?.total_inventory_value || 0}
              </Typography>
            </Grid>
          </Grid>
        </CardContent>
      </Card>
    </Box>
  );
}

export default Analytics;
