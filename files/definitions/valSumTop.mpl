(valSumTop[N,s,+,*,i0,n,W,X,Y,Z]) :=
!(>[x]
	(placeVal[N,s,+,*,i0,n,W,X,x])
	(>[y]
		(placeVal[N,s,+,*,i0,n,W,Y,y])
		(>[z]
			(placeVal[N,s,+,*,i0,n,W,Z,z])
			(>[m]
				(in2[n,m,s])
				(>[w]
					(in2[m,w,W])
					!(sumEq[+,x,y,z,w])
				)
			)
		)
	)
)