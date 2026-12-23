//********************************************************//
// Test: RootSIFT descriptors and descriptor kinds        //
//********************************************************//

#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <tuple>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "cudaImage.h"
#include "cudaSift.h"

int testsPassed = 0;
int testsFailed = 0;

void CHECK(bool condition, const char *msg)
{
  if (condition) {
    std::cout << "  [PASS] " << msg << std::endl;
    testsPassed++;
  } else {
    std::cout << "  [FAIL] " << msg << std::endl;
    testsFailed++;
  }
}

static bool Load(CudaImage &img, cv::Mat &fimg, const char *path)
{
  cv::Mat src = cv::imread(path, 0);
  if (src.empty())
    return false;
  src.convertTo(fimg, CV_32FC1);
  img.Allocate(fimg.cols, fimg.rows, iAlignUp(fimg.cols, 128), false, NULL, (float *)fimg.data);
  img.Download();
  return true;
}

static const SiftPoint *Points(const SiftData &data)
{
#ifdef MANAGEDMEM
  return data.m_data;
#else
  return data.h_data;
#endif
}

// RootSIFT descriptors are those of SIFT divided by their L1 norm, then square-rooted
void TestRootSiftDescriptors(CudaImage &img)
{
  std::cout << "\n--- Test: RootSIFT descriptors ---" << std::endl;
  SiftData sift, root;
  InitSiftData(sift, 32768, true, true);
  InitSiftData(root, 32768, true, true);
  CHECK(sift.layout==SiftDescriptorLayout::CudaSift && sift.normalization==SiftNormalization::Sift,
        "InitSiftData: CudaSift layout, SIFT normalization");
  ExtractSift(sift, img, 5, 1.0f, 3.0f);
  ExtractSift(root, img, 5, 1.0f, 3.0f, 0.0f, false, 0, true);
  CHECK(sift.normalization==SiftNormalization::Sift, "ExtractSift: SIFT normalization by default");
  CHECK(root.layout==SiftDescriptorLayout::CudaSift && root.normalization==SiftNormalization::RootSift,
        "ExtractSift(rootSift = true): CudaSift layout, RootSIFT normalization");
  CHECK(sift.numPts>0 && sift.numPts==root.numPts, "Same number of points");
  // The kernels append the points in an order that changes from run to run, and the orientation
  // histograms are summed with float atomics, so orientations (and with them the descriptors)
  // can differ in their last bits between two extractions: sort the points by position and
  // compare orientations and descriptors within tolerances
  auto key = [](const SiftPoint &p) { return std::make_tuple(p.ypos, p.xpos, p.scale, p.orientation); };
  auto byPosition = [&](const SiftPoint &a, const SiftPoint &b) { return key(a) < key(b); };
  const int numPts = std::min(sift.numPts, root.numPts);
  std::vector<SiftPoint> s(Points(sift), Points(sift) + numPts), r(Points(root), Points(root) + numPts);
  std::sort(s.begin(), s.end(), byPosition);
  std::sort(r.begin(), r.end(), byPosition);
  int samePos = 0, sameDesc = 0, unitNorm = 0;
  double maxErr = 0.0, maxAngle = 0.0;
  for (int i=0;i<numPts;i++) {
    const double angle = std::fabs(s[i].orientation - r[i].orientation);
    maxAngle = std::max(maxAngle, angle);
    if (s[i].xpos==r[i].xpos && s[i].ypos==r[i].ypos && s[i].scale==r[i].scale && angle<0.01)
      samePos++;
    double l1 = 0.0, n2 = 0.0, err = 0.0;
    for (int k=0;k<128;k++)
      l1 += std::fabs(s[i].data[k]);
    for (int k=0;k<128;k++) {
      double expected = (l1>0.0 ? std::sqrt(std::fabs(s[i].data[k])/l1) : 0.0);
      err = std::max(err, std::fabs(expected - r[i].data[k]));
      n2 += r[i].data[k]*r[i].data[k];
    }
    maxErr = std::max(maxErr, err);
    if (err<1e-3)
      sameDesc++;
    if (std::fabs(n2 - 1.0)<1e-4 || (l1==0.0 && n2==0.0))
      unitNorm++;
  }
  std::cout << "    " << sift.numPts << " points, max orientation difference " << maxAngle
            << " degrees, max difference from sqrt(SIFT / L1 norm) " << maxErr << std::endl;
  CHECK(samePos==sift.numPts, "Same points as SIFT (orientations within 0.01 degrees)");
  CHECK(sameDesc==sift.numPts, "Descriptors = sqrt(SIFT / its L1 norm), within 1e-3");
  CHECK(unitNorm==sift.numPts, "Descriptors have a unit L2 norm");
  FreeSiftData(sift);
  FreeSiftData(root);
}

// MatchSiftData matches only descriptors of the same kind
void TestMatching(CudaImage &img1, CudaImage &img2)
{
  std::cout << "\n--- Test: matching RootSIFT descriptors ---" << std::endl;
  SiftData sift2, root1, root2;
  InitSiftData(sift2, 32768, true, true);
  InitSiftData(root1, 32768, true, true);
  InitSiftData(root2, 32768, true, true);
  ExtractSift(sift2, img2, 5, 1.0f, 3.0f);
  ExtractSift(root1, img1, 5, 1.0f, 3.0f, 0.0f, false, 0, true);
  ExtractSift(root2, img2, 5, 1.0f, 3.0f, 0.0f, false, 0, true);
#ifndef MANAGEDMEM
  for (int i=0;i<root1.numPts;i++)
    root1.h_data[i].match = -7;
#endif
  double t = MatchSiftData(root1, sift2);
  bool untouched = true;
#ifndef MANAGEDMEM
  for (int i=0;i<root1.numPts;i++)
    untouched = untouched && root1.h_data[i].match==-7;
#endif
  CHECK(t==0.0 && untouched, "RootSIFT against SIFT: not matched");
  MatchSiftData(root1, root2);
  float homography[9];
  int numMatches = 0;
  // RootSIFT scores are closer to 1 than SIFT's, and so are their ambiguities: 0.80 keeps none
  FindHomography(root1, homography, &numMatches, 10000, 0.00f, 0.90f, 5.0f);
  std::cout << "    RootSIFT: " << numMatches << " homography inliers" << std::endl;
  CHECK(numMatches>20, "RootSIFT against RootSIFT: > 20 homography inliers");
  FreeSiftData(sift2);
  FreeSiftData(root1);
  FreeSiftData(root2);
}

int main(int argc, char **argv)
{
  int devNum = 0;
  if (argc > 1) devNum = std::atoi(argv[1]);
  std::cout << "=============================================" << std::endl;
  std::cout << "   CudaSift RootSIFT Tests" << std::endl;
  std::cout << "=============================================" << std::endl;
  InitCuda(devNum);
  CudaImage img1, img2;
  cv::Mat f1, f2;
  bool loaded = Load(img1, f1, "data/img1.png") && Load(img2, f2, "data/img2.png");
  CHECK(loaded, "Images loaded");
  if (loaded) {
    TestRootSiftDescriptors(img1);
    TestMatching(img1, img2);
  }
  std::cout << "\n=============================================" << std::endl;
  std::cout << "  Results: " << testsPassed << " passed, " << testsFailed << " failed" << std::endl;
  std::cout << "=============================================" << std::endl;
  return testsFailed > 0 ? 1 : 0;
}
