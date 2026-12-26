(complLaw[N,s,+,*,i0,k,j,W,A,B]) :=
(>[a]
	(placeVal[N,s,+,*,i0,k,W,A,a])
	(>[b]
		(placeVal[N,s,+,*,i0,k,W,B,b])
		(>[w]
			(in2[j,w,W])
			(sumSucc[s,+,a,b,w])
		)
	)
)