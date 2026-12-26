(exclPair[*,i0,X,Z]) :=
(>[i,x]
	(in2[i,x,X])
	(>[z]
		(in2[i,z,Z])
		(in3[x,z,i0,*])
	)
)