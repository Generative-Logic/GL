(incSpec[N,s,+,*,i0,i1,k,W,A,C,S]) :=
!(>[a]
	(placeVal[N,s,+,*,i0,k,W,A,a])
	(>[x]
		(placeVal[N,s,+,*,i0,k,W,S,x])
		(>[m]
			(in2[k,m,s])
			(>[w]
				(in2[m,w,W])
				(>[y]
					(in2[m,y,C])
					!(incEq[+,*,a,i1,x,y,w])
				)
			)
		)
	)
)