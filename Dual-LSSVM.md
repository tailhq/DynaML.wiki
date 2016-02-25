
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




## LSSVM in DynaML

### Choice of Kernel

## Useful Links

### DynaML API
* [Dual LSSVM]()

### DynaML Examples
