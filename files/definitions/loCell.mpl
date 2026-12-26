(loCell[i0,i1,i,X,Z,h]) :=
!(>[x]
	(in2[i,x,X])
	(>[z]
		(in2[i,z,Z])
		!(carryCell[i0,i1,x,z,i0,h])
	)
)