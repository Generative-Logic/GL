(pairStep[+,*,c,i,Y,h,q]) :=
(>[j]
	(in3[j,c,i,+])
	(>[d]
		(in2[j,d,Y])
		(>[y]
			(in2[i,y,Y])
			(mac[+,*,h,q,d,y])
		)
	)
)