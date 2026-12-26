(valSumTopLaw[N,s,+,*,i0,n,j,W,X,Y,Z]) :=
(>[x]
	(placeVal[N,s,+,*,i0,n,W,X,x])
	(>[y]
		(placeVal[N,s,+,*,i0,n,W,Y,y])
		(>[z]
			(placeVal[N,s,+,*,i0,n,W,Z,z])
			(>[w]
				(in2[j,w,W])
				(sumEq[+,x,y,z,w])
			)
		)
	)
)