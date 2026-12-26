(chainLaw[N,s,+,*,i0,k,j,W,A,C,S]) :=
(>[a]
	(placeVal[N,s,+,*,i0,k,W,A,a])
	(>[x]
		(placeVal[N,s,+,*,i0,k,W,S,x])
		(>[w]
			(in2[j,w,W])
			(>[c]
				(in2[i0,c,C])
				(>[y]
					(in2[j,y,C])
					(incEq[+,*,a,c,x,y,w])
				)
			)
		)
	)
)