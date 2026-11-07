/* python bindings */

#include <string>
#include <omp.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

#include "interpolator.cuh"
#include "integrate.cuh"

//------------------------------------------------------------------------------

// from m-CUBES
// Macro for checking cuda errors following a cuda launch or api call
#define cudaCheckError()                                                       \
{                                                                            \
  cudaError_t e = cudaGetLastError();                                        \
  if (e != cudaSuccess) {                                                    \
    printf("Cuda failure %s:%d: '%s'\n",                                     \
           __FILE__,                                                         \
           __LINE__,                                                         \
           cudaGetErrorString(e));                                           \
    exit(EXIT_FAILURE);                                                      \
  }                                                                          \
}

//------------------------------------------------------------------------------

py::array_t<double> p_mm(
py::array_t<double>& logk_eval, const int len_logk_eval,
py::array_t<double>& log_plin, py::array_t<double>& log_klin, const int size,
double lambda, std::string term, double epsrel, double epsabs, bool epsabs_scale,
int print_results, int n_calls) {

	// computes N-loop power spectrum
  std::vector<double> results(len_logk_eval);

  int num_gpus;
  cudaGetDeviceCount(&num_gpus);

  auto buf_log_klin  =  log_klin.unchecked<1>();
  auto buf_log_plin  =  log_plin.unchecked<1>();
  auto buf_logk_eval = logk_eval.unchecked<1>();

  // make a stack here so we can return the numpy array while still freeing the python GIL
  {
  py::gil_scoped_release release;

  #pragma omp parallel
  {
  // threads are initialized, now we can set the data on the GPUs
  int thread_id = omp_get_thread_num(); // get OMP thread number
  int gpu_id = thread_id % num_gpus;    // map thread number to GPU number
  cudaSetDevice(gpu_id);                // set the active GPU to the GPU number

  cudaDeviceSetLimit(cudaLimitStackSize, 2048); // required to be set on all devices
  // If more than two loops, may need to increase stack size.

  // read in the logk and logp
  double* logk = (double*)malloc(size*sizeof(double));
  double* logp = (double*)malloc(size*sizeof(double));

  for (int i = 0; i<size; i++) {
    logk[i] = buf_log_klin(i);
    logp[i] = buf_log_plin(i);
  }

  // Verbose level
  bool print_chi2 = false;
  if (print_results >= 2) { print_chi2 = true;}

  // set up static integration data and malloc on GPU
  int_data  h_idata = int_init(logk, logp, size, lambda);
  int_data* d_idata;
  cudaMalloc(&d_idata, sizeof(int_data));

  // stream that the integration will run on.
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // OMP loop with load balancing (the dynamic part)
	#pragma omp for schedule(dynamic)
  for (int i=0; i<len_logk_eval; i++) {
    h_idata.logk1_eval=buf_logk_eval(i); // set the logk_eval

    // Verbosity level
    if (print_results >= 1){ printf("k[%d] = %f\n", i, exp(buf_logk_eval(i)));}

    // copy the host idata to the device version we mallocd earlier
    cudaMemcpyAsync(d_idata, &h_idata, sizeof(int_data), cudaMemcpyHostToDevice, stream);
    cudaCheckError(); // safety, but should be find and consistent.

    // if epsabs_scale means to set epsabs -> epsabs * p_lin(k)
    double _epsabs;
    if (epsabs_scale) {
      double step_size = (logk[size-1] - logk[0])/size;
      int idx = floor((h_idata.logk1_eval-logk[0])/step_size);
      idx = max(0, min(idx, size-2));
      double slope = (logp[idx+1] - logp[idx])/step_size;
      _epsabs = epsabs * exp(logp[idx] + (h_idata.logk1_eval-logk[idx]) * slope);
      if (print_results >= 2) {printf("epsabs = %f\n", _epsabs);}
    }
    else {_epsabs = epsabs;}

    if ("1"==term) { 
    	results[i] = integrate_1loop(d_idata, epsrel, _epsabs, n_calls, stream, print_chi2);
    }
    else if ("2"==term) {
      results[i] = integrate_2loop(d_idata, epsrel, _epsabs, n_calls, stream, print_chi2);
    }
    else if ("quad"==term) {
      results[i] =  integrate_quad(d_idata, epsrel, _epsabs, n_calls, stream, print_chi2);
    }
    else{printf("Term not allowed\n");}
  }

  cudaStreamSynchronize(stream); // wait for all streams to finish
  cudaFree(d_idata);             // cuda free the device int_data
  cudaStreamDestroy(stream);     // destroy the streams

  int_free(h_idata); // free the host int_data

  // free the mallocd arrays
  free(logk);
  free(logp);
  }
  }

  return py::array_t<double>(len_logk_eval, results.data());
}

py::array_t<double> b_mmm(
py::array_t<double>& logk1_eval, py::array_t<double>& logk2_eval, 
py::array_t<double>& k2_theta_eval, 
//py::array_t<double>& logk3_eval,
const int len_logk_eval,
py::array_t<double>& log_plin, py::array_t<double>& log_klin, const int size,
double lambda, std::string term, double epsrel, double epsabs, bool epsabs_scale,
int print_results, int n_calls) {
  // computes 1-loop bispectrum
  std::vector<double> results(len_logk_eval);

  int num_gpus;
  cudaGetDeviceCount(&num_gpus);

  auto buf_log_klin      = log_klin.unchecked<1>();
  auto buf_log_plin      = log_plin.unchecked<1>();
  auto buf_logk1_eval    = logk1_eval.unchecked<1>();
  auto buf_logk2_eval    = logk2_eval.unchecked<1>();
  auto buf_k2_theta_eval = k2_theta_eval.unchecked<1>();
  //auto buf_logk3_eval    = logk3_eval.unchecked<1>();

  // make a stack here so we can return the numpy array while still freeing the python GIL
  {
  py::gil_scoped_release release;

  #pragma omp parallel
  {
  // threads are initialized, now we can set the data on the GPUs
  int thread_id = omp_get_thread_num(); // get OMP thread number
  int gpu_id = thread_id % num_gpus;    // map thread number to GPU number
  cudaSetDevice(gpu_id);                // set the active GPU to the GPU number

  cudaDeviceSetLimit(cudaLimitStackSize, 2048); // required to be set on all devices
  // If more than two loops, may need to increase stack size.

  // read in the logk and logp
  double* logk = (double*)malloc(size*sizeof(double));
  double* logp = (double*)malloc(size*sizeof(double));

  for (int i = 0; i<size; i++) {
    logk[i] = buf_log_klin(i);
    logp[i] = buf_log_plin(i);
  }

  // set up static integration data and malloc on GPU
  int_data  h_idata = int_init(logk, logp, size, lambda);
  int_data* d_idata;
  cudaMalloc(&d_idata, sizeof(int_data));

  // stream that the integration will run on.
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // Verbose level
  bool print_chi2 = false;
  if (print_results > 1) { print_chi2 = true;}

  // OMP loop with load balancing (the dynamic part)
  #pragma omp for schedule(dynamic)
  for (int i=0; i<len_logk_eval; i++) {
    h_idata.logk1_eval = buf_logk1_eval(i); // set the logk1_eval
    h_idata.logk2_eval = buf_logk2_eval(i); // set the logk2_eval
    h_idata.k2_theta   = buf_k2_theta_eval(i); // set the theta_eval
    //h_idata.logk3_eval = buf_logk3_eval(i); // set the logk3_eval

    // Verbosity level
    if (print_results >= 1){ 
      //printf("k1[%d] = %f, k2[%d] = %f, k3[%d] = %f\n", i, exp(buf_logk1_eval(i)), i, exp(buf_logk2_eval(i)), i, exp(buf_logk3_eval(i)));
      printf("k1[%d] = %f, k2[%d] = %f, k2theta[%d] = %f\n", i, exp(buf_logk1_eval(i)), i, exp(buf_logk2_eval(i)), i, buf_k2_theta_eval(i));
    }

    // copy the host idata to the device version we mallocd earlier
    cudaMemcpyAsync(d_idata, &h_idata, sizeof(int_data), cudaMemcpyHostToDevice, stream);
    cudaCheckError(); // safety, but should be find and consistent.

    // if epsabs_scale means to set epsabs -> epsabs * p_lin(k)
    double _epsabs;
    if (epsabs_scale) {
      _epsabs = epsabs * abs(evaluate_bispectrum_0loop(d_idata));
      if (print_results >= 2) {printf("epsabs = %f\n", _epsabs);}
    }
    else {_epsabs = epsabs;}



    if ("0" == term) { results[i] = evaluate_bispectrum_0loop(d_idata);}
    if ("1" == term) { results[i] = integrate_bispectrum_1loop(d_idata, epsrel, _epsabs, n_calls, stream, print_chi2);}
    if ("soundspeed" == term) { results[i] = evaluate_bispectrum_soundspeed_0loop(d_idata);}
    if ("quad1" == term) { results[i] = evaluate_bispectrum_quad1_0loop(d_idata);}
    if ("quad2" == term) { results[i] = evaluate_bispectrum_quad2_0loop(d_idata);}
    if ("quad3" == term) { results[i] = evaluate_bispectrum_quad3_0loop(d_idata);}
  }

  cudaStreamSynchronize(stream); // wait for all streams to finish
  cudaFree(d_idata);             // cuda free the device int_data
  cudaStreamDestroy(stream);     // destroy the streams

  int_free(h_idata); // free the host int_data

  // free the mallocd arrays
  free(logk);
  free(logp);
  }
  }

  return py::array_t<double>(len_logk_eval, results.data());
}



PYBIND11_MODULE(pycudeft, m) {
  m.def("p_mm",  &p_mm,  "Computes matter-matter power spectrum",    py::return_value_policy::move);
  m.def("b_mmm", &b_mmm, "Computes matter-matter-matter bispectrum", py::return_value_policy::move);
}