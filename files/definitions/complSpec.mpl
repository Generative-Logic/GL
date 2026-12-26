(complSpec[N,s,+,*,i0,k,W,A,B]) :=
!(>[a]
	(placeVal[N,s,+,*,i0,k,W,A,a])
	(>[b]
		(placeVal[N,s,+,*,i0,k,W,B,b])
		(>[m]
			(in2[k,m,s])
			(>[w]
				(in2[m,w,W])
				!(sumSucc[s,+,a,b,w])
			)
		)
	)
)