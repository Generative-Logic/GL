(valStep[N,s,+,*,i0,r,k,W,A,v]) :=
!(>[p]
	(placeVal[N,s,+,*,i0,r,W,A,p])
	(>[d]
		(in2[k,d,A])
		(>[w]
			(in2[k,w,W])
			(>[e]
				(mac[+,*,p,d,w,e])
				!(=[e,v])
			)
		)
	)
)