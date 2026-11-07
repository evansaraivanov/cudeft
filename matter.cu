/* Key problem: CUDA requires CUDA specific math */
/* Need to write ARMADILLO-free integrands       */

#include <cuda_runtime.h>
#include <vector_types.h>
#include <cstdio>
#include <iostream>

#include "spt.cuh"
#include "interpolator.cuh"
#include "matter.cuh"

#define M_PI 3.14159265358979323846

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
    1-Loop  ------------------------------------------------------------------*/

__host__ __device__ double integrand_1loop(
  double integration_vars[], 
  size_t dim, 
  void * userdata
) {
 	// read the static integration information (k-mode, cutoff, etc)
 	struct int_data * data = (struct int_data *)userdata;

 	double k = exp(data->logk1_eval);

 	// read the integration variables and construct the vectors
 	double q = exp(integration_vars[0]);
 	double qtheta1 = integration_vars[1];
	
 	// jacobian for spherical coords
 	const double fourier_factor = 1/pow(2*M_PI,3);
 	double jac = 2.0 * M_PI * q*q*q * sin(qtheta1); 

  // compute dot products
  double kmq = sqrt(k*k + q*q - 2.0*k*q*cos(qtheta1));
  double kpq = sqrt(k*k + q*q + 2.0*k*q*cos(qtheta1));

  // compute the SPT kernels;
  double Q2_1[6] = {
    -q*sin(qtheta1), 0, k-q*cos(qtheta1), 
     q*sin(qtheta1), 0,   q*cos(qtheta1)
  };
  double Q2_2[6] = {
    q*sin(qtheta1), 0, k+q*cos(qtheta1), 
   -q*sin(qtheta1), 0,  -q*cos(qtheta1)
  };
  double Q3[9]   = {
     0,              0,  k,
     q*sin(qtheta1), 0,  q*cos(qtheta1),
    -q*sin(qtheta1), 0, -q*cos(qtheta1)
  }; 

  // get the interpolated power spectrum values we need
  double P_k   = exp(lin_interp(data, log(k)));
  double P_q   = exp(lin_interp(data, log(q)));
  double P_kmq = 0.0;
  double P_kpq = 0.0;


	// compute the kernels in IR safe
	double2 K2_1 = make_double2(0.0, 0.0);
	double2 K2_2 = make_double2(0.0, 0.0);

  const int idxs2[2] = {0,1};
  const int idxs3[3] = {0,1,2};

	if ( (kmq - q) > 0 ) {
    K2_1 = spt_kernels_cuda(2, Q2_1, idxs2, data->kernel_data);\
    P_kmq = exp(lin_interp(data, log(kmq)));
  }
  if ( (kpq - q) > 0 ) {
    K2_2 = spt_kernels_cuda(2, Q2_2, idxs2, data->kernel_data);
    P_kpq = exp(lin_interp(data, log(kpq)));
  }

	double2 K3 = spt_kernels_cuda(3, Q3, idxs3, data->kernel_data);

	return fourier_factor*jac*
    (   2.0*K2_1.x * K2_1.x * P_q * P_kmq
    	+ 2.0*K2_2.x * K2_2.x * P_q * P_kpq
    	+ 6.0*K3.x            * P_k * P_q   );
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- 2-Loop integrand ---------------------------------------------------------*/

__host__ __device__ double integrand_2loop(
  double integration_vars[], 
  size_t dim, 
  void * userdata
) {
  /* 
    NOTE: I "simplified" the step functions to reduce the number of ifs
  */
  struct int_data * data = (struct int_data *)userdata;

  double k = exp(data->logk1_eval);

  // read the integration variables
  double q1 = exp(integration_vars[0]);
  double qtheta1 = integration_vars[1];
  double q2 = exp(integration_vars[2]);
  double qtheta2 = integration_vars[3];
  double qphi2 = integration_vars[4];

  double sqtheta1 = sin(qtheta1);
  double sqtheta2 = sin(qtheta2);

  double q1x = q1*sqtheta1;
  double q1z = q1*cos(qtheta1);
  double q2x = q2*sqtheta2*cos(qphi2);
  double q2y = q2*sqtheta2*sin(qphi2);
  double q2z = q2*cos(qtheta2);
  
  // jacobian for spherical coords
  const double fourier_factor = 1/pow(2*M_PI,6);
  double jac = 2.0 * M_PI * q1*q1*q1 * sqtheta1 * q2*q2*q2 * sqtheta2; 

  double res = 0.0;

  if (q2>q1) {
    double2 K5, K3_1, K3_2;

    double Q5[15] = {
         0,    0,  k,
       q1x,    0,  q1z,
      -q1x,    0, -q1z,
       q2x,  q2y,  q2z,
      -q2x, -q2y, -q2z
    };

    const int idxs5[5]   = {0, 1, 2, 3, 4};
    const int idxs3_1[3] = {0, 1, 2};
    const int idxs3_2[3] = {0, 3, 4};

    K5   = spt_kernels_cuda(5, Q5, idxs5,   data->kernel_data); // F5(k,q1,-q1, q2, -q2)
    K3_1 = spt_kernels_cuda(3, Q5, idxs3_1, data->kernel_data); // F3(k,q1,-q1)
    K3_2 = spt_kernels_cuda(3, Q5, idxs3_2, data->kernel_data); // F3(k,q2,-q2)

    double logp_k  = lin_interp(data, log(k));
    double logp_q1 = lin_interp(data, log(q1));
    double logp_q2 = lin_interp(data, log(q2));

    res += (60.0*K5.x + 18.0*K3_1.x*K3_2.x) * exp(logp_k + logp_q1 + logp_q2);

    //==============================================================================================
    // F2*F4 terms
    //--------------------------------------------------------------------------

    const int idxs4[4] = {0, 1, 2, 3};
    const int idxs2[2] = {0, 1};
    double2 K2;
    double2 K4;

    double kmq1_squared = k*k + q1*q1 - 2.0*k*q1z;
    double kpq1_squared = k*k + q1*q1 + 2.0*k*q1z;
    double kmq2_squared = k*k + q2*q2 - 2.0*k*q2z;
    double kpq2_squared = k*k + q2*q2 + 2.0*k*q2z;

    double kmq1 = sqrt(kmq1_squared); //sqrt(max(0.0, kmq1_squared));
    double kpq1 = sqrt(kpq1_squared); //sqrt(max(0.0, kpq1_squared));
    double kmq2 = sqrt(kmq2_squared); //sqrt(max(0.0, kmq2_squared));
    double kpq2 = sqrt(kpq2_squared); //sqrt(max(0.0, kpq2_squared));

    double logp_x;
    double Q4[12];

    //--------------------------------------------------------------------------
    if (kmq1 - q1 > 0) {
      Q4[0] =  q1x; Q4[1]  =    0; Q4[2]  =   q1z;
      Q4[3] = -q1x; Q4[4]  =    0; Q4[5]  = k-q1z;
      Q4[6] =  q2x; Q4[7]  =  q2y; Q4[8]  =   q2z;
      Q4[9] = -q2x; Q4[10] = -q2y; Q4[11] =  -q2z;

      K2 = spt_kernels_cuda(2, Q4, idxs2, data->kernel_data);
      K4 = spt_kernels_cuda(4, Q4, idxs4, data->kernel_data);

      logp_x = lin_interp(data, log(kmq1)); //exp(lin_interp(data, log(kmq1)));

      res += 24.0 * K2.x*K4.x * exp(logp_x + logp_q1 + logp_q2); //p_kmq1*p_q1*p_q2;
    }
    //--------------------------------------------------------------------------
    if (kpq1 - q1 > 0) {
      Q4[0] = -q1x; Q4[1]  =    0; Q4[2]  =  -q1z;
      Q4[3] =  q1x; Q4[4]  =    0; Q4[5]  = k+q1z;
      Q4[6] =  q2x; Q4[7]  =  q2y; Q4[8]  =   q2z;
      Q4[9] = -q2x; Q4[10] = -q2y; Q4[11] =  -q2z;

      K2 = spt_kernels_cuda(2, Q4, idxs2, data->kernel_data);
      K4 = spt_kernels_cuda(4, Q4, idxs4, data->kernel_data);

      logp_x = lin_interp(data, log(kpq1));

      res += 24.0 * K2.x*K4.x * exp(logp_x + logp_q1 + logp_q2); //p_kpq1*p_q1*p_q2;
    }
    //--------------------------------------------------------------------------
    if (kmq2 - q2 > 0) {
      Q4[0] =  q2x; Q4[1]  =  q2y; Q4[2]  =   q2z;
      Q4[3] = -q2x; Q4[4]  = -q2y; Q4[5]  = k-q2z;
      Q4[6] =  q1x; Q4[7]  =    0; Q4[8]  =   q1z;
      Q4[9] = -q1x; Q4[10] =    0; Q4[11] =  -q1z;

      K2 = spt_kernels_cuda(2, Q4, idxs2, data->kernel_data);
      K4 = spt_kernels_cuda(4, Q4, idxs4, data->kernel_data);

      logp_x = lin_interp(data, log(kmq2));

      res += 24.0 * K2.x*K4.x * exp(logp_x + logp_q1 + logp_q2); //p_kmq2*p_q1*p_q2;
    }
    //--------------------------------------------------------------------------
    if (kpq2 - q2 > 0) {
      Q4[0] = -q2x; Q4[1]  = -q2y; Q4[2]  =  -q2z;
      Q4[3] =  q2x; Q4[4]  =  q2y; Q4[5]  = k+q2z;
      Q4[6] =  q1x; Q4[7]  =    0; Q4[8]  =   q1z;
      Q4[9] = -q1x; Q4[10] =    0; Q4[11] =  -q1z;

      K2 = spt_kernels_cuda(2, Q4, idxs2, data->kernel_data);
      K4 = spt_kernels_cuda(4, Q4, idxs4, data->kernel_data);

      logp_x = lin_interp(data, log(kpq2));

      res += 24.0 * K2.x*K4.x * exp(logp_x + logp_q1 + logp_q2); //p_kpq2*p_q1*p_q2;
    }
    //==============================================================================================
    // F3^2 terms
    //--------------------------------------------------------------------------
    const int idxs3[3] = {0, 1, 2};
    double2 K3;

    double kmq1mq2_squared = k*k + q1*q1 + q2*q2 - 2.0*k*q1z - 2.0*k*q2z + 2.0*(q1x*q2x + q1z*q2z);
    double kpq1mq2_squared = k*k + q1*q1 + q2*q2 + 2.0*k*q1z - 2.0*k*q2z - 2.0*(q1x*q2x + q1z*q2z);
    double kmq1pq2_squared = k*k + q1*q1 + q2*q2 - 2.0*k*q1z + 2.0*k*q2z - 2.0*(q1x*q2x + q1z*q2z);
    double kpq1pq2_squared = k*k + q1*q1 + q2*q2 + 2.0*k*q1z + 2.0*k*q2z + 2.0*(q1x*q2x + q1z*q2z);

    double kmq1mq2 = sqrt(kmq1mq2_squared); //sqrt(max(0.0, kmq1mq2_squared));
    double kpq1mq2 = sqrt(kpq1mq2_squared); //sqrt(max(0.0, kpq1mq2_squared));
    double kmq1pq2 = sqrt(kmq1pq2_squared); //sqrt(max(0.0, kmq1pq2_squared));
    double kpq1pq2 = sqrt(kpq1pq2_squared); //sqrt(max(0.0, kpq1pq2_squared));

    double Q3[9];

    //--------------------------------------------------------------------------
    if (kmq1mq2 - q2 > 0) {
      Q3[0] =  q1x;     Q3[1] =    0; Q3[2] =   q1z;
      Q3[3] =      q2x; Q3[4] =  q2y; Q3[5] =       q2z;
      Q3[6] = -q1x-q2x; Q3[7] = -q2y; Q3[8] = k-q1z-q2z;

      K3 = spt_kernels_cuda(3, Q3, idxs3, data->kernel_data);

      logp_x = lin_interp(data, log(kmq1mq2));

      res += 9.0 * K3.x*K3.x * exp(logp_x + logp_q1 + logp_q2); //p_q1*p_q2*p_kmq1mq2;
    }
    //--------------------------------------------------------------------------
    if (kpq1mq2 - q2 > 0) {
      Q3[0] = -q1x;     Q3[1] =    0; Q3[2] =  -q1z;
      Q3[3] =      q2x; Q3[4] =  q2y; Q3[5] =       q2z;
      Q3[6] =  q1x-q2x; Q3[7] = -q2y; Q3[8] = k+q1z-q2z;

      K3 = spt_kernels_cuda(3, Q3, idxs3, data->kernel_data);

      logp_x = lin_interp(data, log(kpq1mq2));

      res += 9.0 * K3.x*K3.x * exp(logp_x + logp_q1 + logp_q2); //p_q1*p_q2*p_kpq1mq2;
    }
    //--------------------------------------------------------------------------
    if (kmq1pq2 - q2 > 0) {
      Q3[0] =  q1x;     Q3[1] =    0; Q3[2] =   q1z;
      Q3[3] =     -q2x; Q3[4] = -q2y; Q3[5] =      -q2z;
      Q3[6] = -q1x+q2x; Q3[7] =  q2y; Q3[8] = k-q1z+q2z;

      K3 = spt_kernels_cuda(3, Q3, idxs3, data->kernel_data);

      logp_x = lin_interp(data, log(kmq1pq2));

      res += 9.0 * K3.x*K3.x * exp(logp_x + logp_q1 + logp_q2); //p_q1*p_q2*p_kmq1pq2;
    }
    //--------------------------------------------------------------------------
    if (kpq1pq2 - q2 > 0) {
      Q3[0] = -q1x;     Q3[1] =    0; Q3[2] =  -q1z;
      Q3[3] =     -q2x; Q3[4] = -q2y; Q3[5] =      -q2z;
      Q3[6] =  q1x+q2x; Q3[7] =  q2y; Q3[8] = k+q1z+q2z;

      K3 = spt_kernels_cuda(3, Q3, idxs3, data->kernel_data);

      logp_x = lin_interp(data, log(kpq1pq2));

      res += 9.0 * K3.x*K3.x * exp(logp_x + logp_q1 + logp_q2); //p_q1*p_q2*p_kpq1pq2;
    }
  }
  return fourier_factor*jac*res;
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- Quadratic counterterm integrand ------------------------------------------*/

__host__ __device__ double integrand_quad(
  double integration_vars[], 
  size_t dim, 
  void * userdata
) {
  // read the static integration information (k-mode, cutoff, etc)
  struct int_data * data = (struct int_data *)userdata;

  double k = exp(data->logk1_eval);

  // read the integration variables and construct the vectors
  double q = exp(integration_vars[0]);
  double qtheta1 = integration_vars[1];
  
  // jacobian for spherical coords
  const double fourier_factor = 1/pow(2*M_PI,3);
  double jac = 2.0 * M_PI * q*q*q * sin(qtheta1); 

  // compute dot products
  double kmq = sqrt(k*k + q*q - 2.0*k*q*cos(qtheta1));
  double kpq = sqrt(k*k + q*q + 2.0*k*q*cos(qtheta1));

  // compute the SPT kernels;
  double Q2_1[6] = {
    -q*sin(qtheta1), 0, k-q*cos(qtheta1), 
     q*sin(qtheta1), 0,   q*cos(qtheta1)
  };
  double Q2_2[6] = {
    q*sin(qtheta1), 0, k+q*cos(qtheta1), 
   -q*sin(qtheta1), 0,  -q*cos(qtheta1)
  };

  // get the interpolated power spectrum values we need
  double P_q   = exp(lin_interp(data, log(q)));
  double P_kmq = 0.0;
  double P_kpq = 0.0;


  // compute the kernels in IR safe
  double2 K2_1 = make_double2(0.0, 0.0);
  double2 K2_2 = make_double2(0.0, 0.0);

  const int idxs2[2] = {0,1};

  if ( (kmq - q) > 0 ) {
    K2_1 = spt_kernels_cuda(2, Q2_1, idxs2, data->kernel_data);\
    P_kmq = exp(lin_interp(data, log(kmq)));
  }
  if ( (kpq - q) > 0 ) {
    K2_2 = spt_kernels_cuda(2, Q2_2, idxs2, data->kernel_data);
    P_kpq = exp(lin_interp(data, log(kpq)));
  }

  return fourier_factor*jac *
    (   2.0*K2_1.x * P_q * P_kmq
      + 2.0*K2_2.x * P_q * P_kpq);
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- MATTER BISPECTRUM ----------------------------------------------------------
--------------------------------------------------------------------------------
------------------------------------------------------------------------------*/


/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- 0-loop tree level --------------------------------------------------------*/

__host__ __device__ double bispectrum_0loop(int_data* data) {
  /*
    2 P_L(k2) P_L(k3) F_2(k2,k3) + permutations
  */
  const int idxs1[2] = {1,2};
  const int idxs2[2] = {0,2};
  const int idxs3[2] = {0,1};

  // OLD METHOD: Pass angle between k1 and k2
  double k1  = exp(data->logk1_eval);
  double k2  = exp(data->logk2_eval);
  double k3  = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos(data->k2_theta)); // k1+k2+k3 = 0

  double k2x = k2 * sin(data->k2_theta);
  double k2z = k2 * cos(data->k2_theta);

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2.0*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  // double cos_theta3 = (k2*k2 - k3*k3 - k1*k1)/(2*k1*k3);
  // double sin_theta3 = sqrt(1.0 - cos_theta3*cos_theta3);
  // double k3x = k3 * sin_theta3;
  // double k3z = k3 * cos_theta3;

  double logp_k1 = lin_interp(data, log(k1));
  double logp_k2 = lin_interp(data, log(k2));
  double logp_k3 = lin_interp(data, log(k3));

  double Q3[9] = {
    0.0, 0.0, k1,
    k2x, 0.0, k2z,
    -k2x, 0.0, -k1-k2z
  };
  double2 F2_23 = spt_kernels_cuda(2, Q3, idxs1, data->kernel_data);
  double2 F2_13 = spt_kernels_cuda(2, Q3, idxs2, data->kernel_data);
  double2 F2_12 = spt_kernels_cuda(2, Q3, idxs3, data->kernel_data);

  return 2.0*(
    F2_23.x * exp(logp_k2+logp_k3) + 
    F2_13.x * exp(logp_k1+logp_k3) + 
    F2_12.x * exp(logp_k1+logp_k2));
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- 1-Loop integrand ---------------------------------------------------------*/

__host__ __device__ double B_222(double* Q, double* norms, int_data* data) {
  /*
    //// My version, requires k1>k2 and k1>k3.
    //// If not, then do cyclic permutations until true
    Computes B(k1, k2, k3)
    See equation () for the expression using "standard" expression without 
      full IR safety
    To compute with full IR safety, call this function after modifying Q

    - Q = Array of vectors {k1-q, k2-q, k3-q, q, k1+q, k2+q, k3+q, -q} 
        (in standard permuation)
    - norms has lengths of vectors in Q except for -q because redundant, so length can be 7!
    - data is the bispectrum data
  */
  double2 F2_1;
  double2 F2_2;
  double2 F2_3;

  double logp_q  = lin_interp(data, log(norms[3]));

  int idxs_1[2];
  int idxs_2[2];
  int idxs_3[2];

  double logp_x1;
  double logp_x2;

  bool k3mq_g_q    = norms[2]>norms[3]; // |k3-q| > q
  bool k2pq_g_q    = norms[5]>norms[3]; // |k2+q| > q
  bool k1pq_g_k3mq = norms[4]>norms[2]; // |k1+q| > |k2-q|
  bool k1mq_g_k2pq = norms[0]>norms[5]; // |k1-q| > |k2+q|
  bool k3mq_g_k1pq = norms[2]>norms[4]; // |k2-q| > |k1+q|
  bool q_g_k3mq = norms[3]>norms[2];
  bool q_g_k2pq = norms[3]>norms[5];

  double integrand = 0.0;

  if (k3mq_g_q && k2pq_g_q) {
    idxs_1[0] = 2; idxs_1[1] = 3;
    idxs_2[0] = 5; idxs_2[1] = 7;
    idxs_3[0] = 2; idxs_3[1] = 5;
    F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); // F2(k3-q,q)
    F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); // F2(k2+q,-q)
    F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); // F2(k3-q,k2+q)
    logp_x1 = lin_interp(data, log(norms[2]));                // P_L(|k3-q|)
    logp_x2 = lin_interp(data, log(norms[5]));                // P_L(|k2+q|)
    integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
  }

  // Q2
  if (k3mq_g_q && k1pq_g_k3mq) {
    idxs_1[0] = 2; idxs_1[1] = 3;
    idxs_2[0] = 4; idxs_2[1] = 2;
    idxs_3[0] = 4; idxs_3[1] = 7;
    F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); // F2(k3-q, q)
    F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); // F2(k1+q, k3-q)
    F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); // F2(k1+q, -q)
    logp_x1 = lin_interp(data, log(norms[2]));                // P_L(|k3-q|)
    logp_x2 = lin_interp(data, log(norms[4]));                // P_L(|k1+q|)
    integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
  }

  // Q3
  if (k2pq_g_q && k1mq_g_k2pq) {
    idxs_1[0] = 0; idxs_1[1] = 5;
    idxs_2[0] = 5; idxs_2[1] = 7;
    idxs_3[0] = 0; idxs_3[1] = 3;
    F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); // F2(k1-q, k2+q)
    F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); // F2(k2+q, -q)
    F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); // F2(k1-q, q)
    logp_x1 = lin_interp(data, log(norms[0]));                // P_L(|k1-q|)
    logp_x2 = lin_interp(data, log(norms[5]));                // P_L(|k2+q|)
    integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
  }

  // Q4
  if (q_g_k3mq && q_g_k2pq) {
    idxs_1[0] = 2; idxs_1[1] = 3;
    idxs_2[0] = 5; idxs_2[1] = 7;
    idxs_3[0] = 2; idxs_3[1] = 5;
    F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); // F2(k3-q,q)
    F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); // F2(k2+q,-q)
    F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); // F2(k3-q,k2+q)
    logp_x1 = lin_interp(data, log(norms[2]));                // P_L(|k3-q|)
    logp_x2 = lin_interp(data, log(norms[5]));                // P_L(|k2+q|)
    integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
  }

  return integrand;
}

// __host__ __device__ double B_222(double* Q, double* norms, int_data* data) {
//   //// Baldauf version
//   /*
//     Computes B(k1, k2, k3)
//     See equation () for the expression using "standard" expression without 
//       full IR safety
//     To compute with fullIR safety, call this function after modifying Q

//     - Q = Array of vectors {k1-q, k2-q, k3-q, q, k1+q, k2+q, k3+q, -q} 
//         (in standard permuation)
//     - norms has lengths of vectors in Q except for -q because redundant, so length can be 7!
//     - data is the bispectrum data
//   */
//   double2 F2_1;
//   double2 F2_2;
//   double2 F2_3;

//   double logp_q  = lin_interp(data, log(norms[3]));

//   int idxs_1[2];
//   int idxs_2[2];
//   int idxs_3[2];

//   double logp_x1;
//   double logp_x2;

//   bool k1pq_g_q = norms[4]>norms[3];
//   bool k2mq_g_q = norms[1]>norms[3];
//   bool k3mq_g_q = norms[2]>norms[3];
//   bool k3pq_g_q = norms[6]>norms[3];

//   double integrand = 0.0;

//   // permutation 1
//   if (k1pq_g_q && k2mq_g_q) {
//     idxs_1[0] = 4; idxs_1[1] = 7; // k1+q, -q
//     idxs_2[0] = 4; idxs_2[1] = 1; // k1+q, k2-q
//     idxs_3[0] = 1; idxs_3[1] = 0; // k2-q, q
//     F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); 
//     F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); 
//     F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); 
//     logp_x1 = lin_interp(data, log(norms[1]));                // P_L(|k2-q|)
//     logp_x2 = lin_interp(data, log(norms[4]));                // P_L(|k1+q|)
//     integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
//   }

//   // permutation2 k1 <-> k3
//   if (k3pq_g_q && k2mq_g_q) {
//     idxs_1[0] = 6; idxs_1[1] = 7; // k3+q, -q
//     idxs_2[0] = 6; idxs_2[1] = 1; // k3+q, k2-q
//     idxs_3[0] = 1; idxs_3[1] = 0; // k2-q, q
//     F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); 
//     F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); 
//     F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); 
//     logp_x1 = lin_interp(data, log(norms[1]));                // P_L(|k2-q|)
//     logp_x2 = lin_interp(data, log(norms[6]));                // P_L(|k3+q|)
//     integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
//   }

//   // permutation 3 k2 <-> k3
//   if (k1pq_g_q && k3mq_g_q) {
//     idxs_1[0] = 4; idxs_1[1] = 7; // k1+q, -q
//     idxs_2[0] = 4; idxs_2[1] = 2; // k1+q, k3-q
//     idxs_3[0] = 2; idxs_3[1] = 0; // k3-q, q
//     F2_1 = spt_kernels_cuda(2, Q, idxs_1, data->kernel_data); 
//     F2_2 = spt_kernels_cuda(2, Q, idxs_2, data->kernel_data); 
//     F2_3 = spt_kernels_cuda(2, Q, idxs_3, data->kernel_data); 
//     logp_x1 = lin_interp(data, log(norms[2]));                // P_L(|k3-q|)
//     logp_x2 = lin_interp(data, log(norms[4]));                // P_L(|k1+q|)
//     integrand += 8.0*F2_1.x*F2_2.x*F2_3.x*exp(logp_q + logp_x1 + logp_x2);
//   }

//   return integrand;
// }

__host__ __device__ double B_321_1(double* Q, double* norms, int_data* data) {
  /* 
    Q has {k1, k2, k3, q, k1-q, k2-q, k3-q}
    norms has lengths of {k1, k2, k3, q, k1-q, k2-q, k3-q}
  */
  double2 F2;
  double2 F3;

  double logp_k1 = lin_interp(data, log(norms[0]));
  double logp_k2 = lin_interp(data, log(norms[1]));
  double logp_k3 = lin_interp(data, log(norms[2]));
  double logp_q  = lin_interp(data, log(norms[3]));

  bool k1mq_g_q = norms[4]>norms[3]; //k1mq > q;
  bool k2mq_g_q = norms[5]>norms[3]; //k2mq > q;
  bool k3mq_g_q = norms[6]>norms[3]; //k3mq > q;

  int idxs1[2];
  int idxs2[3];

  double logp_x;

  double integrand = 0.0;

  // permutation 1: k1, k2, k3
  if (k2mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 5;
    idxs2[0] = 2; idxs2[1] = 3; idxs2[2] = 5;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[5]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k3 + logp_x + logp_q);
  }

  // permutation 2: k1, k3, k2 -or- k2 <-> k3
  if (k3mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 6;
    idxs2[0] = 1; idxs2[1] = 3; idxs2[2] = 6;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[6]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k2 + logp_x + logp_q);
  }

  // permutation 3: k2, k1, k3 -or- k2 <-> k1
  if (k1mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 4;
    idxs2[0] = 2; idxs2[1] = 3; idxs2[2] = 4;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[4]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k3 + logp_x + logp_q);
  }

  // permutation 4: k2, k3, k1 -or- k1->k3, k3->k2, k2->k1
  if (k3mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 6;
    idxs2[0] = 0; idxs2[1] = 3; idxs2[2] = 6;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[6]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k1 + logp_x + logp_q);
  }

  // permuation 5: k3, k2, k1 -or- k3<->k1
  if (k2mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 5;
    idxs2[0] = 0; idxs2[1] = 3; idxs2[2] = 5;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[5]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k1 + logp_x + logp_q);
  }

  // permuation 6: k3, k1, k2 -or- k1->k2, k2->k3, k3->k1
  if (k1mq_g_q) {
    idxs1[0] = 3; idxs1[1] = 4;
    idxs2[0] = 1; idxs2[1] = 3; idxs2[2] = 4;
    F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
    F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
    logp_x = lin_interp(data, log(norms[4]));
    integrand += 12.0*F2.x*F3.x*exp(logp_k2 + logp_x + logp_q);
  }

  return integrand;
}

__host__ __device__ double B_321_2(double* Q, double* norms, int_data* data) {
  /* 
    Q has {k1, k2, k3, q, -q}
    norms has the lengths of the vectors {k1, k2, k3, q} in that order
  */

  double2 F2;
  double2 F3;

  int idxs1[2];
  int idxs2[3];

  double logp_k1 = lin_interp(data, log(norms[0]));
  double logp_k2 = lin_interp(data, log(norms[1]));
  double logp_k3 = lin_interp(data, log(norms[2]));
  double logp_q  = lin_interp(data, log(norms[3]));

  double integrand = 0.0;

  // permutation 1: k1, k2, k3
  idxs1[0] = 1; idxs1[1] = 2;
  idxs2[0] = 2; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k2 + logp_k3 + logp_q);

  // permutation 2: k1, k3, k2
  idxs1[0] = 2; idxs1[1] = 1;
  idxs2[0] = 1; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k2 + logp_k3 + logp_q);

  // permutation 3: k2, k1, k3
  idxs1[0] = 0; idxs1[1] = 2;
  idxs2[0] = 2; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k1 + logp_k3 + logp_q);

  // permutation 4: k2, k3, k1
  idxs1[0] = 2; idxs1[1] = 0;
  idxs2[0] = 0; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k1 + logp_k3 + logp_q);

  // permutation 5: k3, k2, k1
  idxs1[0] = 1; idxs1[1] = 0;
  idxs2[0] = 0; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k1 + logp_k2 + logp_q);

  // permutation 6: k3, k1, k2
  idxs1[0] = 0; idxs1[1] = 1;
  idxs2[0] = 1; idxs2[1] = 3; idxs2[2] = 4;
  F2 = spt_kernels_cuda(2, Q, idxs1, data->kernel_data);
  F3 = spt_kernels_cuda(3, Q, idxs2, data->kernel_data);
  integrand += 6.0 * F2.x * F3.x * exp(logp_k1 + logp_k2 + logp_q);

  return integrand;
}

__host__ __device__ double B_411(double* Q, double* norms, int_data* data) {
  /* 
    Q has {k1, k2, k3, q, -q}
    norms has the lengths of the vectors {k1, k2, k3, q} in that order
  */

  double2 F4;
  int idxs[4];

  double logp_k1 = lin_interp(data, log(norms[0]));
  double logp_k2 = lin_interp(data, log(norms[1]));
  double logp_k3 = lin_interp(data, log(norms[2]));
  double logp_q  = lin_interp(data, log(norms[3]));

  double integrand = 0.0;

  // first permuation: k1, k2, k3
  idxs[0] = 1; idxs[1] = 2; idxs[2] = 3; idxs[3] = 4;
  F4 = spt_kernels_cuda(4, Q, idxs, data->kernel_data);
  integrand += 12.0 * F4.x * exp(logp_q + logp_k2 + logp_k3);

  // second permuation: k2, k1, k3
  idxs[0] = 0; idxs[1] = 2; idxs[2] = 3; idxs[3] = 4;
  F4 = spt_kernels_cuda(4, Q, idxs, data->kernel_data);
  integrand += 12.0 * F4.x * exp(logp_q + logp_k1 + logp_k3);

  // third permuation: k3, k1, k2
  idxs[0] = 0; idxs[1] = 1; idxs[2] = 3; idxs[3] = 4;
  F4 = spt_kernels_cuda(4, Q, idxs, data->kernel_data);
  integrand += 12.0 * F4.x * exp(logp_q + logp_k1 + logp_k2);

  return integrand;
}

__host__ __device__ double bispectrum_1loop(
  double integration_vars[],
  size_t dim, 
  void * userdata
) {
  /* copmutes all diagrams with IR safety a-la senatore */
  struct int_data * data = (struct int_data *)userdata;

  double q     = exp(integration_vars[0]);
  double phi   = integration_vars[1]; // Azimuthal angle
  double theta = integration_vars[2]; // Polar angle

  double cos_phi = cos(phi);
  double sin_phi = sin(phi);
  double cos_theta = cos(theta);
  double sin_theta = sin(theta);

  // OLD METHOD: Pass angle between k1 and k2
  double k1 = exp(data->logk1_eval);
  double k2 = exp(data->logk2_eval);
  double sin_k2_theta = sin(data->k2_theta);
  double cos_k2_theta = cos(data->k2_theta);

  double k2x = k2*sin_k2_theta;
  double k2z = k2*cos_k2_theta;
  
  double k3 = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos_k2_theta); // k1+k2+k3 = 0

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  // double cos_theta3 = (k2*k2 - k3*k3 - k1*k1)/(2*k1*k3);
  // double sin_theta3 = sqrt(1.0 - cos_theta3*cos_theta3);
  // double k3x = k3 * sin_theta3;
  // double k3z = k3 * cos_theta3;

  // I think now it is more readable to write out x, y, z components of vectors
  double qx = q*sin_theta*cos_phi;
  double qy = q*sin_theta*sin_phi;
  double qz = q*cos_theta;

  double k3x = -k2x;
  double k3z = -k2z - k1;

  double integrand = 0.0;

  //----------------------------------------------------------------------------
  // B_(411) -------------------------------------------------------------------
  // Need to consider three permuations of the momenta
  // This diagram may not have subleading divergences

  double Q5[15];
  double norms4[4] = {k1, k2, k3, q}; // |k1|, |k2|, |k3|, |q|

  Q5[0]  = 0.0; Q5[1]  = 0.0; Q5[2]  = k1;  // 0: k1
  Q5[3]  = k2x; Q5[4]  = 0.0; Q5[5]  = k2z; // 1: k2
  Q5[6]  = k3x; Q5[7]  = 0.0; Q5[8]  = k3z; // 2: k3
  Q5[9]  =  qx; Q5[10] =  qy; Q5[11] =  qz; // 3: q
  Q5[12] = -qx; Q5[13] = -qy; Q5[14] = -qz; // 4: -q
  integrand += 2.0*B_411(Q5, norms4, data);

  // // symmetrize over angles
  // Q5[0]  = 0.0; Q5[1]  = 0.0; Q5[2]  = k1;  // 0: k1
  // Q5[3]  = k2x; Q5[4]  = 0.0; Q5[5]  = k2z; // 1: k2
  // Q5[6]  = k3x; Q5[7]  = 0.0; Q5[8]  = k3z; // 2: k3
  // Q5[9]  =  qx; Q5[10] =  qy; Q5[11] = -qz; // 3: q
  // Q5[12] = -qx; Q5[13] = -qy; Q5[14] =  qz; // 4: -q
  // integrand += B_411(Q5, norms4, data);


  //----------------------------------------------------------------------------
  // B_(321)^II ----------------------------------------------------------------
  // There are 6 permuations, and we need to symmetrize over mu=cos(theta)
  // This diagram may not have subleading divergences

  Q5[0]  = 0.0; Q5[1]  = 0.0; Q5[2]  = k1;  // 0: k1
  Q5[3]  = k2x; Q5[4]  = 0.0; Q5[5]  = k2z; // 1: k2
  Q5[6]  = k3x; Q5[7]  = 0.0; Q5[8]  = k3z; // 2: k3
  Q5[9]  =  qx; Q5[10] =  qy; Q5[11] =  qz; // 3: q
  Q5[12] = -qx; Q5[13] = -qy; Q5[14] = -qz; // 4: -q  
  integrand += 2.0*B_321_2(Q5, norms4, data);

  // // symmetrize over angles
  // Q5[0]  = 0.0; Q5[1]  = 0.0; Q5[2]  = k1;  // 0: k1
  // Q5[3]  = k2x; Q5[4]  = 0.0; Q5[5]  = k2z; // 1: k2
  // Q5[6]  = k3x; Q5[7]  = 0.0; Q5[8]  = k3z; // 2: k3
  // Q5[9]  =  qx; Q5[10] =  qy; Q5[11] = -qz; // 3: q
  // Q5[12] = -qx; Q5[13] = -qy; Q5[14] =  qz; // 4: -q
  // integrand += B_321_2(Q5, norms4, data);

  //----------------------------------------------------------------------------
  // B_(321)^I -----------------------------------------------------------------
  // There are 6 permuations, and we need to symmetrize over mu=cos(theta)
  // This diagram DOES have subleading divergences (verified in mathematica)
  // These are mapped to the origin via step functions

  double Q7[21];
  double norms7[7];

  Q7[0] = 0.0;  Q7[1]  = 0.0; Q7[2]  = k1;        // 0: k1
  Q7[3]  = k2x; Q7[4]  = 0.0; Q7[5]  = k2z;       // 1: k2
  Q7[6]  = k3x; Q7[7]  = 0.0; Q7[8]  = k3z;       // 2: k3
  Q7[9]  =  qx; Q7[10] =  qy; Q7[11] = qz;        // 3: q
  Q7[12] = -qx; Q7[13] = -qy; Q7[14] = k1-qz;     // 4: k1-q
  Q7[15] = k2x-qx; Q7[16] = -qy; Q7[17] = k2z-qz; // 5: k2-q
  Q7[18] = k3x-qx; Q7[19] = -qy; Q7[20] = k3z-qz; // 6: k3-q

  norms7[0] = k1;                                                  // |k1|
  norms7[1] = k2;                                                  // |k2|
  norms7[2] = k3;                                                  // |k3|
  norms7[3] = q;                                                   // |q|
  norms7[4] = sqrt(qx*qx + qy*qy + (k1-qz)*(k1-qz));               // |k1-q|
  norms7[5] = sqrt((k2x-qx)*(k2x-qx) + qy*qy + (k2z-qz)*(k2z-qz)); // |k2-q|
  norms7[6] = sqrt((k3x-qx)*(k3x-qx) + qy*qy + (k3z-qz)*(k3z-qz)); // |k3-q|

  integrand += B_321_1(Q7, norms7, data);

  // symmetrize over angles
  // Q7[0] = 0.0;  Q7[1]  = 0.0; Q7[2]  = k1;        // 0: k1
  // Q7[3]  = k2x; Q7[4]  = 0.0; Q7[5]  = k2z;       // 1: k2
  // Q7[6]  = k3x; Q7[7]  = 0.0; Q7[8]  = k3z;       // 2: k3
  // Q7[9]  =  qx; Q7[10] =  qy; Q7[11] = -qz;       // 3: q
  // Q7[12] = -qx; Q7[13] = -qy; Q7[14] = k1+qz;     // 4: k1-q
  // Q7[15] = k2x-qx; Q7[16] = -qy; Q7[17] = k2z+qz; // 5: k2-q
  // Q7[18] = k3x-qx; Q7[19] = -qy; Q7[20] = k3z+qz; // 6: k3-q

  // norms7[0] = k1;                                                  // |k1| 
  // norms7[1] = k2;                                                  // |k2| 
  // norms7[2] = k3;                                                  // |k3| 
  // norms7[3] = q;                                                   // |q| 
  // norms7[4] = sqrt(qx*qx + qy*qy + (k1+qz)*(k1+qz));               // |k1-q|
  // norms7[5] = sqrt((k2x-qx)*(k2x-qx) + qy*qy + (k2z+qz)*(k2z+qz)); // |k2-q|
  // norms7[6] = sqrt((k3x-qx)*(k3x-qx) + qy*qy + (k3z+qz)*(k3z+qz)); // |k3-q|
  Q7[0] = 0.0;     Q7[1]  = 0.0; Q7[2]  = k1;     // 0: k1
  Q7[3]  = k2x;    Q7[4]  = 0.0; Q7[5]  = k2z;    // 1: k2
  Q7[6]  = k3x;    Q7[7]  = 0.0; Q7[8]  = k3z;    // 2: k3
  Q7[9]  = -qx;    Q7[10] = -qy; Q7[11] = -qz;    // 3: -q
  Q7[12] =  qx;    Q7[13] =  qy; Q7[14] = k1+qz;  // 4: k1+q
  Q7[15] = k2x+qx; Q7[16] =  qy; Q7[17] = k2z+qz; // 5: k2+q
  Q7[18] = k3x+qx; Q7[19] =  qy; Q7[20] = k3z+qz; // 6: k3+q

  norms7[0] = k1;                                                  // |k1|
  norms7[1] = k2;                                                  // |k2|
  norms7[2] = k3;                                                  // |k3|
  norms7[3] = q;                                                   // |q|
  norms7[4] = sqrt(qx*qx + qy*qy + (k1+qz)*(k1+qz));               // |k1+q|
  norms7[5] = sqrt((k2x+qx)*(k2x+qx) + qy*qy + (k2z+qz)*(k2z+qz)); // |k2+q|
  norms7[6] = sqrt((k3x+qx)*(k3x+qx) + qy*qy + (k3z+qz)*(k3z+qz)); // |k3+q|
  integrand += B_321_1(Q7, norms7, data);

  //----------------------------------------------------------------------------
  // B_(222) -------------------------------------------------------------------
  // There are no permutations to consider
  // This diagram DOES have subleading divergences (verified in mathematica)
  // This term has the most amount of step functions

  double Q8[24];

  Q8[0] = -qx;     Q8[1]  = -qy; Q8[2]  = k1-qz;  // 0: k1-q
  Q8[3]  = k2x-qx; Q8[4]  = -qy; Q8[5]  = k2z-qz; // 1: k2-q
  Q8[6]  = k3x-qx; Q8[7]  = -qy; Q8[8]  = k3z-qz; // 2: k3-q
  Q8[9]  = qx;     Q8[10] =  qy; Q8[11] = qz;     // 3: q
  Q8[12] = qx;     Q8[13] =  qy; Q8[14] = k1+qz;  // 4: k1+q
  Q8[15] = k2x+qx; Q8[16] =  qy; Q8[17] = k2z+qz; // 5: k2+q
  Q8[18] = k3x+qx; Q8[19] =  qy; Q8[20] = k3z+qz; // 6: k3+q
  Q8[21] = -qx;    Q8[22] = -qy; Q8[23] = -qz;    // 7: -q

  norms7[0] = sqrt(qx*qx + qy*qy + (k1-qz)*(k1-qz));               // |k1-q|
  norms7[1] = sqrt((k2x-qx)*(k2x-qx) + qy*qy + (k2z-qz)*(k2z-qz)); // |k2-q|
  norms7[2] = sqrt((k3x-qx)*(k3x-qx) + qy*qy + (k3z-qz)*(k3z-qz)); // |k3-q|
  norms7[3] = q;                                                   // |q|
  norms7[4] = sqrt(qx*qx + qy*qy + (k1+qz)*(k1+qz));               // |k1+q|
  norms7[5] = sqrt((k2x+qx)*(k2x+qx) + qy*qy + (k2z+qz)*(k2z+qz)); // |k2+q|
  norms7[6] = sqrt((k3x+qx)*(k3x+qx) + qy*qy + (k3z+qz)*(k3z+qz)); // |k3+q|

  integrand += B_222(Q8, norms7, data);

  Q8[0] =  qx;     Q8[1]  =  qy; Q8[2]  = k1+qz;  // 0: k1+q
  Q8[3]  = k2x+qx; Q8[4]  =  qy; Q8[5]  = k2z+qz; // 1: k2+q
  Q8[6]  = k3x+qx; Q8[7]  =  qy; Q8[8]  = k3z+qz; // 2: k3+q
  Q8[9]  = -qx;    Q8[10] = -qy; Q8[11] = -qz;    // 3: -q
  Q8[12] = -qx;    Q8[13] = -qy; Q8[14] = k1-qz;  // 4: k1-q
  Q8[15] = k2x-qx; Q8[16] = -qy; Q8[17] = k2z-qz; // 5: k2-q
  Q8[18] = k3x-qx; Q8[19] = -qy; Q8[20] = k3z-qz; // 6: k3-q
  Q8[21] =  qx;    Q8[22] =  qy; Q8[23] =  qz;    // 7: q

  norms7[0] = sqrt(qx*qx + qy*qy + (k1+qz)*(k1+qz));               // |k1+q|
  norms7[1] = sqrt((k2x+qx)*(k2x+qx) + qy*qy + (k2z+qz)*(k2z+qz)); // |k2+q|
  norms7[2] = sqrt((k3x+qx)*(k3x+qx) + qy*qy + (k3z+qz)*(k3z+qz)); // |k3+q|
  norms7[3] = q;                                                   // |q|
  norms7[4] = sqrt(qx*qx + qy*qy + (k1-qz)*(k1-qz));               // |k1-q|
  norms7[5] = sqrt((k2x-qx)*(k2x-qx) + qy*qy + (k2z-qz)*(k2z-qz)); // |k2-q|
  norms7[6] = sqrt((k3x-qx)*(k3x-qx) + qy*qy + (k3z-qz)*(k3z-qz)); // |k3-q|

  integrand += B_222(Q8, norms7, data);

  const double fourier_factor = 1/pow(2*M_PI,3);

  return 0.5*q*q*q*sin_theta*fourier_factor*integrand;
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- 1-loop counterterms ------------------------------------------------------*/

// Two-derivative term
__host__ __device__ double bispectrum_soundspeed_0loop(int_data* data) {
  const int idxs1[2] = {1,2};
  const int idxs2[2] = {0,2};
  const int idxs3[2] = {0,1};

  // OLD METHOD:
  double k1  = exp(data->logk1_eval);
  double k2  = exp(data->logk2_eval);
  double k3  = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos(data->k2_theta)); // k1+k2+k3 = 0

  double k2x = k2 * sin(data->k2_theta);
  double k2z = k2 * cos(data->k2_theta);

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  double logp_k1 = lin_interp(data, log(k1));
  double logp_k2 = lin_interp(data, log(k2));
  double logp_k3 = lin_interp(data, log(k3));

  double Q3[9] = {
    0.0, 0.0, k1,
    k2x, 0.0, k2z,
    -k2x, 0.0, -k1-k2z
  };

  double2 F2_23 = spt_kernels_cuda(2, Q3, idxs1, data->kernel_data);
  double2 F2_13 = spt_kernels_cuda(2, Q3, idxs2, data->kernel_data);
  double2 F2_12 = spt_kernels_cuda(2, Q3, idxs3, data->kernel_data);

  return 
    (k1*k1 + k2*k2 + k3*k3) * F2_23.x * exp(logp_k2 + logp_k3) +
    (k2*k2 + k1*k1 + k3*k3) * F2_13.x * exp(logp_k1 + logp_k3) + 
    (k3*k3 + k1*k1 + k2*k2) * F2_12.x * exp(logp_k1 + logp_k2);
}

// Quadratic term
__host__ __device__ double bispectrum_quadratic1_0loop(int_data* data) {
  const int idxs1[2] = {1,2};
  const int idxs2[2] = {0,2};
  const int idxs3[2] = {0,1};

  // OLD METHOD
  double k1  = exp(data->logk1_eval);
  double k2  = exp(data->logk2_eval);
  double k3  = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos(data->k2_theta)); // k1+k2+k3 = 0

  double k2x = k2 * sin(data->k2_theta);
  double k2z = k2 * cos(data->k2_theta);

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  double logp_k1 = lin_interp(data, log(k1));
  double logp_k2 = lin_interp(data, log(k2));
  double logp_k3 = lin_interp(data, log(k3));

  double Q3[9] = {
    0.0, 0.0, k1,
    k2x, 0.0, k2z,
    -k2x, 0.0, -k1-k2z
  };

  double E_21_23 = quadratic1_vertex(Q3, idxs1); // (k2+k3)*2 
  double E_21_13 = quadratic1_vertex(Q3, idxs2); // (k1+k3)*2 
  double E_21_12 = quadratic1_vertex(Q3, idxs3); // (k1+k2)*2 

  return 2.0*(
    E_21_23 * exp(logp_k2+logp_k3) + 
    E_21_13 * exp(logp_k1+logp_k3) + 
    E_21_12 * exp(logp_k1+logp_k2));
}

__host__ __device__ double bispectrum_quadratic2_0loop(int_data* data) {
  const int idxs1[2] = {1,2};
  const int idxs2[2] = {0,2};
  const int idxs3[2] = {0,1};

  double k1  = exp(data->logk1_eval);
  double k2  = exp(data->logk2_eval);
  double k3  = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos(data->k2_theta)); // k1+k2+k3 = 0

  double k2x = k2 * sin(data->k2_theta);
  double k2z = k2 * cos(data->k2_theta);

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  double logp_k1 = lin_interp(data, log(k1)); // k2, k3
  double logp_k2 = lin_interp(data, log(k2));
  double logp_k3 = lin_interp(data, log(k3));

  double Q3[9] = {
    0.0, 0.0, k1,
    k2x, 0.0, k2z,
    -k2x, 0.0, -k1-k2z
  };
  double E_22_23 = quadratic2_vertex(Q3, idxs1);
  double E_22_13 = quadratic2_vertex(Q3, idxs2);
  double E_22_12 = quadratic2_vertex(Q3, idxs3);

  return 2.0*(
    E_22_23 * exp(logp_k2+logp_k3) + 
    E_22_13 * exp(logp_k1+logp_k3) + 
    E_22_12 * exp(logp_k1+logp_k2));
}

__host__ __device__ double bispectrum_quadratic3_0loop(int_data* data) {
  const int idxs1[2] = {1,2};
  const int idxs2[2] = {0,2};
  const int idxs3[2] = {0,1};

  double k1  = exp(data->logk1_eval);
  double k2  = exp(data->logk2_eval);
  double k3  = sqrt(k1*k1 + k2*k2 + 2.0*k1*k2*cos(data->k2_theta)); // k1+k2+k3 = 0

  double k2x = k2 * sin(data->k2_theta);
  double k2z = k2 * cos(data->k2_theta);

  // NEW METHOD: Pass k1, k2, and k3 magnitudes
  // double k1  = exp(data->logk1_eval);
  // double k2  = exp(data->logk2_eval);
  // double k3  = exp(data->logk3_eval);

  // double cos_theta2 = (k3*k3 - k2*k2 - k1*k1)/(2*k1*k2);
  // double sin_theta2 = sqrt(1.0 - cos_theta2*cos_theta2);
  // double k2x = k2 * sin_theta2;
  // double k2z = k2 * cos_theta2;

  double logp_k1 = lin_interp(data, log(k1));
  double logp_k2 = lin_interp(data, log(k2));
  double logp_k3 = lin_interp(data, log(k3));

  double Q3[9] = {
    0.0, 0.0, k1,
    k2x, 0.0, k2z,
    -k2x, 0.0, -k1-k2z
  };
  double E_23_23 = quadratic3_vertex(Q3, idxs1);
  double E_23_13 = quadratic3_vertex(Q3, idxs2);
  double E_23_12 = quadratic3_vertex(Q3, idxs3);

  return 2.0*(
    E_23_23 * exp(logp_k2+logp_k3) + 
    E_23_13 * exp(logp_k1+logp_k3) + 
    E_23_12 * exp(logp_k1+logp_k2));
}
