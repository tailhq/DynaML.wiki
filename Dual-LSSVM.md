
## Least Squares Support Vector Machines

The Least Squares Support Vector Machine is a modification of the classical Support Vector Machine, please see the [book](http://www.amazon.com/Least-Squares-Support-Vector-Machines/dp/9812381511) for a complete background.

### Formulation

In case of LSSVM regression one aims to solve the following optimization problem

[[http://mathurl.com/gwq76ff.png]]

subject to the constraints

[[http://mathurl.com/h6gjmfm.png]]

### KKT Conditions and Solution

To apply the [Karush Kuhn Tucker Conditions](https://en.wikipedia.org/wiki/Karush%E2%80%93Kuhn%E2%80%93Tucker_conditions), we construct the _Lagrangian_.

[[http://mathurl.com/h7daqa2.png]]

The application of the KKT conditions gives us the following result.

[[http://mathurl.com/z7crsg9.png]]

The matrix _K_ is known as the _kernel matrix_ which is a symmetric positive definite matrix constructed from the _kernel function_ which can be expressed as a dot product of the feature maps ![](http://mathurl.com/zw2znvp.png). 

[[http://mathurl.com/hrvxvgr.png]]

Solving this linear system yields the following predictor.

[[http://mathurl.com/jcxblvn.png]]

## LSSVM in DynaML

```scala
val kernel = new ...
val data: Stream[(DenseVector[Double], Double)] = ... 
val model = new DLSSVM(data, data.length, kernel)
model.setRegParam(1.5).learn()
```

### Choice of Kernel

The kernel function plays a big role in the suitability of this model to a particular data analysis problem, for more information on various kernel functions see [[Kernels]].

## Useful Links

### DynaML API
* [Dual LSSVM](https://transcendent-ai-labs.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.svm.DLSSVM)