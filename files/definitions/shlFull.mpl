(shlFull[N,s,+,*,i0,n,m,k,W,A,S,Q]) :=
(>[x]
	(placeVal[N,s,+,*,i0,n,W,S,x])
	(>[a]
		(placeVal[N,s,+,*,i0,n,W,A,a])
		(>[q]
			(placeVal[N,s,+,*,i0,n,W,Q,q])
			(>[w]
				(in2[k,w,W])
				(>[v]
					(in2[m,v,W])
					(shlSplitEq[+,*,x,v,q,w,a])
				)
			)
		)
	)
)