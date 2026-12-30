#pragma once
#include <string>
#include <vector>
enum LayerType { LDense, LConv, LPool, LGcn, LRelu, LLeaky, LSigmoid, LTanh };
struct Layer { int type; int units; };          // units: neurons (Dense, GCN) or filters (Conv)
// head: 0 softmax, 1 KNN on the learned features, 2 KNN then softmax. Rows [0, nTrain) are used for training.
std::string trainDeep(std::vector<std::vector<double>> X, const std::vector<int>& y, size_t nTrain, int classes,
                      const std::vector<Layer>& layers, int head, int epochs, double rate, unsigned seed);
