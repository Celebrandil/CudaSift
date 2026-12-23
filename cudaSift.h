#ifndef CUDASIFT_H
#define CUDASIFT_H

#include <cstdint>
#include "cudaImage.h"

typedef struct {
  float xpos;
  float ypos;   
  float scale;
  float sharpness;
  float edgeness;
  float orientation;
  float score;
  float ambiguity;
  int match;
  float match_xpos;
  float match_ypos;
  float match_error;
  float subsampling;
  float empty[3];
  float data[128];
} SiftPoint;

// How the descriptors of a SiftData (SiftPoint::data) were made. Descriptors of different
// layouts or normalizations can't be compared: MatchSiftData refuses to match them.
// The layout of the 128 values: CudaSift's (ExtractSift), or the order of the bins of OpenCV's
// or VLFeat's SIFT, for extractors that reproduce those
enum class SiftDescriptorLayout : uint8_t { CudaSift = 0, OpenCV = 1, VLFeat = 2 };
// The normalization: SIFT's (unit L2 norm, values clamped at 0.2 and renormalized), or RootSIFT
// (Arandjelovic and Zisserman, Three things everyone should know to improve object retrieval,
// CVPR 2012): the SIFT descriptor divided by its L1 norm, then the square root of each value,
// which has a unit L2 norm too. The Euclidean distance of RootSIFT descriptors is the
// Hellinger distance of the SIFT ones. Their scores and ambiguities are closer to 1, so they
// need higher thresholds (maxAmbiguity 0.90 keeps about as many matches as 0.80 does for SIFT).
enum class SiftNormalization : uint8_t { Sift = 0, RootSift = 1 };

typedef struct {
  int numPts;         // Number of available Sift points
  int maxPts;         // Number of allocated Sift points
#ifdef MANAGEDMEM
  SiftPoint *m_data;  // Managed data
#else
  SiftPoint *h_data;  // Host (CPU) data
  SiftPoint *d_data;  // Device (GPU) data
#endif
  SiftDescriptorLayout layout;        // set by InitSiftData and the extraction
  SiftNormalization normalization;    // set by InitSiftData and the extraction
} SiftData;

void InitCuda(int devNum = 0);
float *AllocSiftTempMemory(int width, int height, int numOctaves, bool scaleUp = false);
void FreeSiftTempMemory(float *memoryTmp);
// rootSift: RootSIFT descriptors instead of SIFT ones (siftData.normalization)
void ExtractSift(SiftData &siftData, CudaImage &img, int numOctaves, double initBlur, float thresh, float lowestScale = 0.0f, bool scaleUp = false, float *tempMemory = 0, bool rootSift = false);
void InitSiftData(SiftData &data, int num = 1024, bool host = false, bool dev = true);
void FreeSiftData(SiftData &data);
void PrintSiftData(SiftData &data);
// Returns 0 without matching, with a message on stderr, if the descriptors of the two sets have
// different layouts or normalizations (SiftData::layout, SiftData::normalization)
double MatchSiftData(SiftData &data1, SiftData &data2);
double FindHomography(SiftData &data,  float *homography, int *numMatches, int numLoops = 1000, float minScore = 0.85f, float maxAmbiguity = 0.95f, float thresh = 5.0f);

#endif
