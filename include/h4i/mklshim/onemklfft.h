// Copyright 2021-2023 UT-Battelle
// See LICENSE.txt in the root of the source distribution for license info.
# pragma once

namespace H4I::MKLShim
{

  // check functions
  void checkFFTQueue(Context *ctxt);
  void checkFFTPlan(Context *ctxt, fftDescriptorSR *descSR);
  // void testFFTPlan(Context *ctxt, fftDescriptorSR *descSR, int Nbytes, float *idata, float *odata);
  void testFFTPlan(Context *ctxt, fftDescriptorSR *descSR, int Nbytes, float *idata);


  // create the fft descriptor
  fftDescriptorSR* createFFTDescriptorSR(Context *ctxt, int64_t nx);
  fftDescriptorSC* createFFTDescriptorSC(Context *ctxt, int64_t nx);
  fftDescriptorDR* createFFTDescriptorDR(Context *ctxt, int64_t nx);
  fftDescriptorDC* createFFTDescriptorDC(Context *ctxt, int64_t nx);

  // create the multi-dimensional fft descriptor
  fftDescriptorSR* createFFTDescriptorSR(Context *ctxt, std::vector<std::int64_t> dimensions);
  fftDescriptorSC* createFFTDescriptorSC(Context *ctxt, std::vector<std::int64_t> dimensions);
  fftDescriptorDR* createFFTDescriptorDR(Context *ctxt, std::vector<std::int64_t> dimensions);
  fftDescriptorDC* createFFTDescriptorDC(Context *ctxt, std::vector<std::int64_t> dimensions);

  // stride-aware version for PlanMany with padded embeddings (FWD=real, BWD=complex strides)
  fftDescriptorSR* createFFTDescriptorSR(Context *ctxt, std::vector<std::int64_t> dimensions,
                                          std::vector<std::int64_t> fwd_strides,
                                          std::vector<std::int64_t> bwd_strides);

  // batched, strided layout for PlanMany (strides in oneMKL form: index 0 is the offset)
  struct fftLayout
  {
      std::vector<std::int64_t> dimensions;
      std::vector<std::int64_t> fwd_strides;
      std::vector<std::int64_t> bwd_strides;
      std::int64_t fwd_distance;
      std::int64_t bwd_distance;
      std::int64_t number_of_transforms;
  };

  fftDescriptorSR* createFFTDescriptorSR(Context *ctxt, const fftLayout &layout);
  fftDescriptorSC* createFFTDescriptorSC(Context *ctxt, const fftLayout &layout);
  fftDescriptorDR* createFFTDescriptorDR(Context *ctxt, const fftLayout &layout);
  fftDescriptorDC* createFFTDescriptorDC(Context *ctxt, const fftLayout &layout);

  void recommitFFTDescriptorSR(Context *ctxt, fftDescriptorSR *desc);

  // Rebind each FFT descriptor type onto ctxt->queue (after SetStream/Update).
  void rebindFFTDescriptorSR(Context *ctxt, fftDescriptorSR *desc);
  void rebindFFTDescriptorSC(Context *ctxt, fftDescriptorSC *desc);
  void rebindFFTDescriptorDR(Context *ctxt, fftDescriptorDR *desc);
  void rebindFFTDescriptorDC(Context *ctxt, fftDescriptorDC *desc);

  // destroy the fft descriptor
  void destroyFFTDescriptorSR(Context *ctxt, fftDescriptorSR *descSR);
  void destroyFFTDescriptorSC(Context *ctxt, fftDescriptorSC *descSC);
  void destroyFFTDescriptorDR(Context *ctxt, fftDescriptorDR *descDR);
  void destroyFFTDescriptorDC(Context *ctxt, fftDescriptorDC *descDC);

  // Single precision, Real starting domain
  void fftExecR2C(Context *ctxt, fftDescriptorSR *descSR, float *idata, float _Complex *odata);
  void fftExecC2R(Context *ctxt, fftDescriptorSR *descSR, float _Complex *idata, float *odata);

  // Single precision, Complex starting domain
  void fftExecC2Cforward(Context *ctxt, 
		         fftDescriptorSC *descSC, 
		         float _Complex *idata, 
		         float _Complex *odata);
  void fftExecC2Cbackward(Context *ctxt, 
                          fftDescriptorSC *descSC,
                          float _Complex *idata,
                          float _Complex *odata);

  // Double precision, Real starting domain
  void fftExecD2Z(Context *ctxt, fftDescriptorDR *descDR, double *idata, double _Complex *odata);
  void fftExecZ2D(Context *ctxt, fftDescriptorDR *descDR, double _Complex *idata, double *odata);

  // Double precision, Complex starting domain
  void fftExecZ2Zforward(Context *ctxt,
                         fftDescriptorDC *descDC,
                         double _Complex *idata,
                         double _Complex *odata);
  void fftExecZ2Zbackward(Context *ctxt,
                          fftDescriptorDC *descDC,
                          double _Complex *idata,
                          double _Complex *odata);


} // namespace
