(valSumLaw[N,s,+,*,i0,n,W,X,Y,Z]) :=
(>[x]
	(placeVal[N,s,+,*,i0,n,W,X,x])
	(>[y]
		(placeVal[N,s,+,*,i0,n,W,Y,y])
		(>[z]
			(placeVal[N,s,+,*,i0,n,W,Z,z])
			(in3[x,y,z,+])
		)
	)
)